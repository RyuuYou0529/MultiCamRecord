from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import json
import os
from pathlib import Path
from threading import Event, Lock
import time

import numpy as np
import zarr
from zarr.storage import LocalStore

from .processing import display_gray8
from .schema import (
    DEFAULT_CHUNK_FRAMES,
    DEFAULT_SHARD_FRAMES,
    DEFAULT_TIME_CHUNK,
    SCHEMA_VERSION,
    TIME_FIELD_DTYPES,
    TIME_FIELDS,
)


EXPORT_CONTAINERS: dict[str, dict] = {
    "mp4": {"label": "MP4 (.mp4)", "ext": ".mp4", "av_format": "mp4"},
    "mkv": {"label": "MKV (.mkv)", "ext": ".mkv", "av_format": "matroska"},
    "avi": {"label": "AVI (.avi)", "ext": ".avi", "av_format": "avi"},
}

EXPORT_CODECS: dict[str, dict] = {
    "h265": {
        "label": "H.265 / HEVC (Efficient)",
        "codec": "libx265",
        "containers": ("mp4", "mkv"),
        "lossless": False,
        "supports_crf": True,
        "supports_preset": True,
        "default_crf": 18,
        "default_preset": "fast",
    },
    "h264": {
        "label": "H.264 / AVC (Compatible)",
        "codec": "libx264",
        "containers": ("mp4", "mkv", "avi"),
        "lossless": False,
        "supports_crf": True,
        "supports_preset": True,
        "default_crf": 18,
        "default_preset": "fast",
    },
    "ffv1": {
        "label": "FFV1 (Lossless · Native 8/16-bit)",
        "codec": "ffv1",
        "containers": ("mkv", "avi"),
        "lossless": True,
        "supports_crf": False,
        "supports_preset": False,
        "default_crf": 0,
        "default_preset": "",
    },
    "h264_lossless": {
        "label": "H.264 (Lossless · 8-bit)",
        "codec": "libx264",
        "containers": ("mp4", "mkv"),
        "lossless": True,
        "supports_crf": False,
        "supports_preset": True,
        "default_crf": 0,
        "default_preset": "fast",
    },
    "h265_lossless": {
        "label": "H.265 (Lossless · 8-bit)",
        "codec": "libx265",
        "containers": ("mp4", "mkv"),
        "lossless": True,
        "supports_crf": False,
        "supports_preset": True,
        "default_crf": 0,
        "default_preset": "fast",
    },
}

EXPORT_PRESETS: tuple[str, ...] = ("ultrafast", "veryfast", "fast", "medium", "slow")


class ExportCancelled(RuntimeError):
    """Raised when a multi-camera video export is cancelled mid-flight."""


def _safe_file_stem(text: str, fallback: str = "export") -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in str(text).strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def _make_metered_store(root, *, read_only: bool = False):
    class MeteredStore(LocalStore):
        def __init__(self, store_root, *, read_only: bool = False):
            super().__init__(store_root, read_only=read_only)
            self.bytes_written = 0
            self._meter_lock = Lock()

        async def set(self, key, value):
            await super().set(key, value)
            with self._meter_lock:
                self.bytes_written += len(value)

        def set_sync(self, key, value):
            super().set_sync(key, value)
            with self._meter_lock:
                self.bytes_written += len(value)

    return MeteredStore(root, read_only=read_only)


class SessionWriter:
    """Write multi-camera frames and timestamps atomically in shard-aligned batches."""

    def __init__(
        self,
        path: str | Path,
        configs: list,
        *,
        sync_mode: str,
        target_fps: float,
        planned_count: int = 0,
        period_us: int = 33_333,
        pulse_us: int = 100,
        compression: bool = True,
        prefix: str = "",
    ):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)
        use_compress = bool(compression)
        self.store = _make_metered_store(self.path)
        self.root = zarr.open_group(store=self.store, mode="a", zarr_format=3)

        self.shard_frames = DEFAULT_SHARD_FRAMES
        self.chunk_frames = DEFAULT_CHUNK_FRAMES
        self.time_chunk = DEFAULT_TIME_CHUNK
        # Flush exactly one full shard per write during streaming to guarantee 1.0x write amplification
        self.batch = self.shard_frames

        initial = max(1, int(planned_count))
        self.root.attrs.update(
            dict(
                schema_version=SCHEMA_VERSION,
                state="recording",
                sync_mode=sync_mode,
                prefix=prefix,
                start_utc=datetime.now(timezone.utc).isoformat(),
                host_origin_ns=time.monotonic_ns(),
                target_fps=float(target_fps),
                planned_count=int(planned_count),
                period_us=int(period_us),
                pulse_us=int(pulse_us),
                compression=use_compress,
                shard_frames=self.shard_frames,
                chunk_frames=self.chunk_frames,
                time_chunk=self.time_chunk,
                chain_order=[c.view_name for c in configs] if sync_mode == "daisy_chain" else [],
            )
        )
        cameras = self.root.create_group("cameras")
        self.groups = {}
        self.arrays = {}
        self.counts = {}
        self._time_bufs = {}
        self._cam_locks = {}
        codecs = [zarr.codecs.ZstdCodec(level=1)] if use_compress else []

        for cfg in configs:
            name = cfg.view_name
            group = cameras.create_group(name)
            self.groups[name] = group
            self.counts[name] = 0
            self._time_bufs[name] = {field: [] for field in TIME_FIELDS}
            self._cam_locks[name] = Lock()
            meta = asdict(cfg)
            meta.pop("capabilities", None)
            meta["binning"] = list(cfg.binning)
            meta["roi"] = list(cfg.roi)
            group.attrs.update(
                meta
                | {
                    "committed": 0,
                    "compression": use_compress,
                    "source_dtype": "uint16",
                    "shard_frames": self.shard_frames,
                    "chunk_frames": self.chunk_frames,
                    "hardware_clock": "camera calendar ns since 1970",
                    "host_clock": "monotonic ns at SDK delivery",
                }
            )
            _, _, w, h = cfg.roi
            arrays = {
                "frames": group.create_array(
                    "frames",
                    shape=(initial, h, w),
                    shards=(self.shard_frames, h, w),
                    chunks=(self.chunk_frames, h, w),
                    dtype=f"uint{cfg.bits}",
                    compressors=codecs,
                )
            }
            for field, f_dtype in TIME_FIELD_DTYPES.items():
                arrays[field] = group.create_array(
                    field,
                    shape=(initial,),
                    chunks=(self.time_chunk,),
                    dtype=f_dtype,
                    fill_value=-1,
                    compressors=codecs,
                )
            self.arrays[name] = arrays

    def append(self, name: str, frames: list) -> None:
        if not frames:
            return
        with self._cam_locks[name]:
            start = self.counts[name]
            end = start + len(frames)
            arrays = self.arrays[name]
            capacity, h, w = arrays["frames"].shape
            if end > capacity:
                grown = max(end, capacity * 2, ((end + self.shard_frames - 1) // self.shard_frames) * self.shard_frames)
                arrays["frames"].resize((grown, h, w))
            arrays["frames"][start:end] = np.stack([f.pixels for f in frames])
            tbuf = self._time_bufs[name]
            for field, f_dtype in TIME_FIELD_DTYPES.items():
                tbuf[field].append(np.asarray([getattr(f, field) for f in frames], dtype=f_dtype))
            self.counts[name] = end

    def buffered_column(self, name: str, field: str) -> np.ndarray:
        end = int(self.counts.get(name, 0))
        f_dtype = TIME_FIELD_DTYPES[field]
        parts = (self._time_bufs.get(name) or {}).get(field) or []
        if end <= 0 or not parts:
            return np.empty((0,), dtype=f_dtype)
        return np.concatenate(parts)[:end]

    def finish(
        self,
        state: str,
        reason: str,
        pulses_sent: int,
        *,
        schedule=None,
        received=None,
        dropped=None,
        events=None,
    ) -> None:
        for name, arrays in self.arrays.items():
            end = self.counts[name]
            _, h, w = arrays["frames"].shape
            if arrays["frames"].shape[0] != end:
                arrays["frames"].resize((end, h, w))
            tbuf = self._time_bufs.get(name, {})
            for field, f_dtype in TIME_FIELD_DTYPES.items():
                if arrays[field].shape[0] != end:
                    arrays[field].resize((end,))
                parts = tbuf.get(field) or []
                if end > 0 and parts:
                    arrays[field][:end] = np.concatenate(parts)[:end]
            self.groups[name].attrs["committed"] = end

        attrs = dict(
            state=state,
            reason=reason,
            pulses_sent=int(pulses_sent),
            end_utc=datetime.now(timezone.utc).isoformat(),
            committed=dict(self.counts),
        )
        if received is not None:
            attrs["received"] = dict(received)
        if dropped is not None:
            attrs["dropped"] = dict(dropped)
        if events is not None:
            attrs["events"] = list(events)
        if schedule is not None:
            attrs["trigger_schedule"] = list(schedule)
            if schedule:
                attrs["final_period_us"] = schedule[-1]["period_us"]
        self.root.attrs.update(attrs)


class SessionReader:
    def __init__(self, path: str | Path, *, cache_chunks: int = 48):
        self.path = Path(path)
        self.root = zarr.open_group(str(path), mode="r")
        self.root_attrs = dict(self.root.attrs)
        if self.root_attrs.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported session schema version")
        self.cameras = self.root["cameras"]
        chain = list(self.root_attrs.get("chain_order") or [])
        all_names = list(self.cameras.group_keys())
        if chain:
            rank = {n: i for i, n in enumerate(chain)}
            self.names = sorted(all_names, key=lambda n: (rank.get(n, 9999), n))
        else:
            self.names = sorted(all_names)
        self._counts: dict[str, int] = {}
        self._frame_arrays: dict[str, object] = {}
        self._chunk_frames: dict[str, int] = {}
        self._cam_attrs: dict[str, dict] = {}
        self._read_locks: dict[str, Lock] = {}
        for name in self.names:
            grp = self.cameras[name]
            attrs = dict(grp.attrs)
            self._cam_attrs[name] = attrs
            self._counts[name] = int(attrs["committed"])
            arr = grp["frames"]
            self._frame_arrays[name] = arr
            chunk_n = int(attrs.get("chunk_frames") or 0)
            if chunk_n <= 0:
                chunks = getattr(arr, "chunks", None)
                chunk_n = int(chunks[0]) if chunks else DEFAULT_CHUNK_FRAMES
            self._chunk_frames[name] = max(1, chunk_n)
            self._read_locks[name] = Lock()
        self._cache_cap = max(len(self.names) * 4, int(cache_chunks))
        self._chunk_cache: OrderedDict[tuple[str, int], np.ndarray] = OrderedDict()
        self._cache_lock = Lock()
        self._prefetching: set[tuple[str, int]] = set()
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=min(5, len(self.names)), thread_name_prefix="mc-read")
            if self.names
            else None
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def count(self, name: str) -> int:
        return self._counts[name]

    def frame(self, name: str, index: int) -> np.ndarray:
        total = self._counts[name]
        if not 0 <= index < total:
            raise IndexError(index)
        chunk_len = self._chunk_frames[name]
        chunk_idx = index // chunk_len
        key = (name, chunk_idx)
        with self._cache_lock:
            block = self._chunk_cache.get(key)
            if block is not None:
                self._chunk_cache.move_to_end(key)
                return block[index - chunk_idx * chunk_len]
        with self._read_locks[name]:
            with self._cache_lock:
                block = self._chunk_cache.get(key)
                if block is not None:
                    self._chunk_cache.move_to_end(key)
                    return block[index - chunk_idx * chunk_len]
            c0 = chunk_idx * chunk_len
            c1 = min(total, c0 + chunk_len)
            block = np.asarray(self._frame_arrays[name][c0:c1])
            with self._cache_lock:
                self._chunk_cache[key] = block
                self._chunk_cache.move_to_end(key)
                while len(self._chunk_cache) > self._cache_cap:
                    self._chunk_cache.popitem(last=False)
            return block[index - c0]

    def frames_cached(
        self, requests: list[tuple[str, int | None]]
    ) -> tuple[dict[str, np.ndarray | None], bool]:
        """Non-blocking cache lookup returning (frames_by_name, all_hit)."""
        out: dict[str, np.ndarray | None] = {}
        all_hit = True
        with self._cache_lock:
            for name, idx in requests:
                if idx is None:
                    out[name] = None
                    continue
                chunk_len = self._chunk_frames[name]
                chunk_idx = idx // chunk_len
                key = (name, chunk_idx)
                block = self._chunk_cache.get(key)
                if block is not None:
                    self._chunk_cache.move_to_end(key)
                    out[name] = block[idx - chunk_idx * chunk_len]
                else:
                    all_hit = False
        return out, all_hit

    def frames_batch(self, requests: list[tuple[str, int | None]]) -> dict[str, np.ndarray | None]:
        out: dict[str, np.ndarray | None] = {}
        misses: list[tuple[str, int]] = []
        with self._cache_lock:
            for name, idx in requests:
                if idx is None:
                    out[name] = None
                    continue
                chunk_len = self._chunk_frames[name]
                chunk_idx = idx // chunk_len
                key = (name, chunk_idx)
                block = self._chunk_cache.get(key)
                if block is not None:
                    self._chunk_cache.move_to_end(key)
                    out[name] = block[idx - chunk_idx * chunk_len]
                else:
                    misses.append((name, idx))
        if not misses:
            return out
        if self._pool is None or len(misses) == 1:
            for name, idx in misses:
                out[name] = self.frame(name, idx)
            return out
        futs = [(name, self._pool.submit(self.frame, name, idx)) for name, idx in misses]
        for name, fut in futs:
            out[name] = fut.result()
        return out

    def prefetch(self, requests: list[tuple[str, int | None]]) -> None:
        if self._pool is None:
            return
        to_load: list[tuple[str, int, tuple[str, int]]] = []
        with self._cache_lock:
            for name, idx in requests:
                if idx is None or not 0 <= idx < self._counts.get(name, 0):
                    continue
                chunk_len = self._chunk_frames[name]
                key = (name, idx // chunk_len)
                if key in self._chunk_cache or key in self._prefetching:
                    continue
                self._prefetching.add(key)
                to_load.append((name, idx, key))

        def _run(cam_name: str, frame_idx: int, cache_key: tuple[str, int]) -> None:
            try:
                self.frame(cam_name, frame_idx)
            except Exception:
                pass
            finally:
                with self._cache_lock:
                    self._prefetching.discard(cache_key)

        for cam_name, frame_idx, cache_key in to_load:
            try:
                self._pool.submit(_run, cam_name, frame_idx, cache_key)
            except RuntimeError:
                with self._cache_lock:
                    self._prefetching.discard(cache_key)

    def column(self, name: str, field: str) -> np.ndarray:
        return self.cameras[name][field][: self.count(name)]


class Inspector:
    """Align multi-view recordings either by pulse trigger_id or calibrated physical timeline."""

    def __init__(self, path: str | Path, *, reader_factory=SessionReader):
        self.session = reader_factory(path)
        attrs = getattr(self.session, "root_attrs", None) or dict(self.session.root.attrs)
        self.root_attrs = attrs
        self.sync_mode = str(attrs.get("sync_mode", "daisy_chain"))
        self.period_ns = max(1_000_000, int(attrs.get("period_us", 33_333)) * 1000)
        self.schedule = list(attrs.get("trigger_schedule") or [])
        self.variable_rate = len({int(s["period_us"]) for s in self.schedule}) > 1

        self.host_times, self.hw_times, self.triggers, self.frame_ids = {}, {}, {}, {}
        self.shapes, self.levels = {}, {}
        self.cam_period_ns = {}
        for name in self.session.names:
            grp = self.session.cameras[name]
            cam_attrs = getattr(self.session, "_cam_attrs", {}).get(name) or dict(grp.attrs)
            self.host_times[name] = self.session.column(name, "host_monotonic_ns")
            self.hw_times[name] = self.session.column(name, "hardware_time_ns")
            self.triggers[name] = self.session.column(name, "trigger_id")
            self.frame_ids[name] = self.session.column(name, "camera_frame_id")
            arr = getattr(self.session, "_frame_arrays", {}).get(name) or grp["frames"]
            self.shapes[name] = arr.shape[1:]
            self.levels[name] = (
                int(cam_attrs.get("black", 0)),
                int(cam_attrs.get("white", 65535)),
                float(cam_attrs.get("gamma", 1.0)),
            )
            cam_fps = float(cam_attrs.get("target_fps") or attrs.get("target_fps") or 30.0)
            self.cam_period_ns[name] = round(1e9 / max(0.1, cam_fps))

        non_empty = [n for n in self.session.names if len(self.host_times[n]) > 0]
        self.verified = (
            self.sync_mode != "independent"
            and bool(non_empty)
            and all(
                np.all(self.triggers[n] > 0) and np.all(np.diff(self.triggers[n]) > 0)
                for n in non_empty
            )
        )

        self.rel_times_ns: dict[str, np.ndarray] = {}
        origin_host = min((int(self.host_times[n][0]) for n in non_empty), default=0)
        max_rel_ns = 0
        for name in self.session.names:
            ht = self.host_times[name]
            hwt = self.hw_times[name]
            if not len(ht):
                self.rel_times_ns[name] = np.zeros((0,), dtype="int64")
                continue
            head_offset_ns = int(ht[0]) - origin_host
            if np.all(hwt > 0):
                rel = (hwt.astype("int64") - int(hwt[0])) + head_offset_ns
            else:
                rel = ht.astype("int64") - origin_host
            self.rel_times_ns[name] = rel
            max_rel_ns = max(max_rel_ns, int(rel[-1]))

        if self.sync_mode == "independent" and non_empty:
            self.period_ns = min(self.cam_period_ns[n] for n in non_empty)

        pulses_sent = int(attrs.get("pulses_sent") or 0)
        if self.verified:
            max_trig = max((int(self.triggers[n][-1]) for n in non_empty), default=0)
            self.length = max(max_trig, pulses_sent)
        else:
            self.length = (round(max_rel_ns / self.period_ns) + 1) if non_empty else 0

    def time_seconds(self, tick: int) -> float:
        if self.verified:
            vals = []
            for n in self.session.names:
                idx = self.index_at(n, tick)
                if idx is not None and idx < len(self.rel_times_ns[n]):
                    vals.append(int(self.rel_times_ns[n][idx]))
            if vals:
                return max(0.0, float(np.median(vals)) / 1e9)
        return max(0.0, tick * self.period_ns / 1e9)

    def index_at(self, name: str, tick: int) -> int | None:
        if self.verified:
            ids = self.triggers[name]
            i = int(np.searchsorted(ids, tick + 1))
            return i if i < len(ids) and ids[i] == tick + 1 else None

        rel = self.rel_times_ns.get(name)
        if rel is None or not len(rel):
            return None
        target_ns = tick * self.period_ns
        tol_ns = max(self.period_ns, self.cam_period_ns.get(name, self.period_ns)) // 2
        right = int(np.searchsorted(rel, target_ns))
        candidates = [i for i in (right - 1, right) if 0 <= i < len(rel)]
        if not candidates:
            return None
        best = min(candidates, key=lambda i: abs(int(rel[i]) - target_ns))
        return best if abs(int(rel[best]) - target_ns) <= tol_ns else None

    def image(self, name: str, tick: int) -> np.ndarray | None:
        idx = self.index_at(name, tick)
        return None if idx is None else self.session.frame(name, idx)

    def display_image(self, name: str, tick: int) -> np.ndarray | None:
        raw = self.image(name, tick)
        if raw is None:
            return None
        black, white, gamma = self.levels.get(name, (0, 65535, 1.0))
        return display_gray8(raw, black, white, gamma)

    def slice_ticks(
        self,
        start: int | None = 0,
        stop: int | None = None,
        step: int = 1,
    ) -> range:
        """Resolve Python-style [start:stop:step] (0-based, half-open) against session length."""
        step_i = int(step)
        if step_i <= 0:
            raise ValueError("step must be a positive integer (>= 1)")
        s_start = 0 if start is None else int(start)
        s_stop = self.length if stop is None else int(stop)
        lo, hi, st = slice(s_start, s_stop, step_i).indices(self.length)
        return range(lo, hi, st)

    def export_rate(
        self,
        ticks: range,
        *,
        fps_mode: str = "realtime",
    ) -> Fraction:
        """Compute exact rational output FPS for a tick slice."""
        if fps_mode not in ("realtime", "original"):
            raise ValueError(f"Unsupported fps_mode: {fps_mode}")
        base_rate = Fraction(10**9, self.period_ns)
        if self.variable_rate and len(ticks) > 1:
            span_s = self.time_seconds(ticks[-1]) - self.time_seconds(ticks[0])
            if span_s > 0:
                base_rate = Fraction(round((ticks[-1] - ticks[0]) * 1000), max(1, round(span_s * 1000)))
        rate = (base_rate / max(1, ticks.step)) if fps_mode == "realtime" else base_rate
        return rate.limit_denominator(100_000)

    def export(
        self,
        out_dir: str | Path,
        names: list[str],
        *,
        start: int | None = 0,
        stop: int | None = None,
        step: int = 1,
        container: str = "mp4",
        codec: str = "h265",
        crf: int = 18,
        preset: str = "fast",
        fps_mode: str = "realtime",
        prefix: str | None = None,
        overwrite: bool = False,
        write_manifest: bool = True,
        progress_cb=None,
        cancel_event: Event | None = None,
    ) -> dict[str, object]:
        """
        Export each selected camera view to its own standalone video file (no stitching)
        using Python slice semantics [start:stop:step].
        """
        import av

        if not names:
            raise ValueError("Select at least one camera to export")
        for name in names:
            if name not in self.shapes:
                raise ValueError(f"Unknown camera view: {name}")
        if container not in EXPORT_CONTAINERS:
            raise ValueError(f"Unsupported container: {container}")
        if codec not in EXPORT_CODECS:
            raise ValueError(f"Unsupported codec: {codec}")
        codec_spec = EXPORT_CODECS[codec]
        if container not in codec_spec["containers"]:
            allowed = ", ".join(c.upper() for c in codec_spec["containers"])
            raise ValueError(f"{codec_spec['label']} is not compatible with {container.upper()} (use: {allowed})")

        ticks = self.slice_ticks(start, stop, step)
        n_frames = len(ticks)
        if n_frames == 0:
            raise ValueError("Slice [start:stop:step] selects 0 frames")

        rate = self.export_rate(ticks, fps_mode=fps_mode)
        cont_spec = EXPORT_CONTAINERS[container]
        ext = cont_spec["ext"]
        av_format = cont_spec["av_format"]
        ffmpeg_codec = codec_spec["codec"]
        is_lossless = bool(codec_spec["lossless"])
        crf_val = max(0, min(51, int(crf)))
        preset_val = str(preset or codec_spec["default_preset"])

        dest_dir = Path(out_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        default_prefix = Path(self.session.path).stem
        file_prefix = _safe_file_stem(prefix if prefix is not None else default_prefix, default_prefix)

        targets: dict[str, Path] = {
            name: dest_dir / f"{file_prefix}_{_safe_file_stem(name, name)}{ext}"
            for name in names
        }
        manifest_path = (dest_dir / f"{file_prefix}_manifest.json") if write_manifest else None

        if not overwrite:
            existing = [p for p in targets.values() if p.exists()]
            if manifest_path is not None and manifest_path.exists():
                existing.append(manifest_path)
            if existing:
                raise FileExistsError(f"Output already exists: {existing[0]}")

        staged_parts: list[tuple[Path, Path]] = []
        active_part: Path | None = None
        cam_meta: dict[str, dict] = {}
        missing_ticks_by_cam: dict[str, list[int]] = {}
        total_cams = len(names)

        try:
            for cam_idx, name in enumerate(names):
                if cancel_event is not None and cancel_event.is_set():
                    raise ExportCancelled("Export cancelled")

                dest = targets[name]
                part_path = dest.with_name(f".{dest.name}.part")
                active_part = part_path
                h, w = self.shapes[name]
                cam_attrs = getattr(self.session, "_cam_attrs", {}).get(name) or dict(self.session.cameras[name].attrs)
                arr = getattr(self.session, "_frame_arrays", {}).get(name) or self.session.cameras[name]["frames"]
                src_is_16 = arr.dtype == np.uint16 or int(cam_attrs.get("bits", 8)) > 8
                black, white, gamma = self.levels.get(name, (0, 65535, 1.0))

                with av.open(str(part_path), "w", format=av_format) as movie:
                    video = movie.add_stream(ffmpeg_codec, rate=rate)
                    supported_fmts = {vf.name for vf in (video.codec_context.codec.video_formats or ())}

                    if codec == "ffv1":
                        if src_is_16 and "gray16le" in supported_fmts:
                            pix_fmt = "gray16le"
                            in_fmt = "gray16le"
                            out_dtype = np.uint16
                            use_native_raw = True
                        else:
                            pix_fmt = "gray" if "gray" in supported_fmts else "yuv420p"
                            in_fmt = "gray"
                            out_dtype = np.uint8
                            use_native_raw = not src_is_16
                        opts = {"level": "3", "coder": "1", "context": "1", "g": "1", "slices": "4"}
                    elif codec == "h264_lossless":
                        pix_fmt = "gray" if "gray" in supported_fmts else "yuv420p"
                        in_fmt = "gray"
                        out_dtype = np.uint8
                        use_native_raw = not src_is_16
                        opts = {"crf": "0", "preset": preset_val or "fast"}
                    elif codec == "h265_lossless":
                        pix_fmt = "gray" if "gray" in supported_fmts else "yuv420p"
                        in_fmt = "gray"
                        out_dtype = np.uint8
                        use_native_raw = not src_is_16
                        opts = {"preset": preset_val or "fast", "x265-params": "lossless=1:log-level=error"}
                    elif codec == "h265":
                        pix_fmt = "yuv420p"
                        in_fmt = "gray"
                        out_dtype = np.uint8
                        use_native_raw = False
                        opts = {"crf": str(crf_val), "preset": preset_val or "fast", "x265-params": "log-level=error"}
                    else:  # h264
                        pix_fmt = "yuv420p"
                        in_fmt = "gray"
                        out_dtype = np.uint8
                        use_native_raw = False
                        opts = {"crf": str(crf_val), "preset": preset_val or "fast"}

                    pad_even = pix_fmt == "yuv420p"
                    out_w = w + (w % 2 if pad_even else 0)
                    out_h = h + (h % 2 if pad_even else 0)
                    video.width = out_w
                    video.height = out_h
                    video.pix_fmt = pix_fmt
                    video.options = opts
                    if codec in ("h265", "h265_lossless") and container == "mp4":
                        try:
                            video.codec_tag = "hvc1"
                        except Exception:
                            pass

                    need_pad = (out_h != h) or (out_w != w)
                    blank = np.zeros((out_h, out_w), dtype=out_dtype)
                    missing_ticks: list[int] = []
                    first_src_idx: int | None = None
                    last_src_idx: int | None = None
                    hwt = self.hw_times.get(name)

                    for i, tick in enumerate(ticks):
                        if cancel_event is not None and cancel_event.is_set():
                            raise ExportCancelled("Export cancelled")
                        idx = self.index_at(name, tick)
                        if idx is None:
                            missing_ticks.append(int(tick))
                            frame_arr = blank
                        else:
                            if first_src_idx is None:
                                first_src_idx = idx
                            last_src_idx = idx
                            raw = self.session.frame(name, idx)
                            if use_native_raw:
                                img = np.asarray(raw, dtype=out_dtype)
                            else:
                                img = display_gray8(raw, black, white, gamma)
                            if need_pad:
                                canvas = np.zeros((out_h, out_w), dtype=out_dtype)
                                canvas[:h, :w] = img
                                frame_arr = canvas
                            else:
                                frame_arr = np.ascontiguousarray(img)
                        for packet in video.encode(av.VideoFrame.from_ndarray(frame_arr, format=in_fmt)):
                            movie.mux(packet)
                        if progress_cb is not None and (i == 0 or (i + 1) % 8 == 0 or i + 1 == n_frames):
                            progress_cb(name, cam_idx, total_cams, i + 1, n_frames)

                    for packet in video.encode():
                        movie.mux(packet)

                staged_parts.append((part_path, dest))
                active_part = None
                missing_ticks_by_cam[name] = missing_ticks

                first_hw_ns = int(hwt[first_src_idx]) if (hwt is not None and first_src_idx is not None and first_src_idx < len(hwt)) else None
                last_hw_ns = int(hwt[last_src_idx]) if (hwt is not None and last_src_idx is not None and last_src_idx < len(hwt)) else None
                cam_meta[name] = {
                    "file": dest.name,
                    "resolution": [int(out_w), int(out_h)],
                    "source_resolution": [int(w), int(h)],
                    "source_bits": 16 if src_is_16 else 8,
                    "pix_fmt": pix_fmt,
                    "levels": {"black": int(black), "white": int(white), "gamma": float(gamma)},
                    "missing_frames": len(missing_ticks),
                    "first_source_index": first_src_idx,
                    "last_source_index": last_src_idx,
                    "first_hardware_time_ns": first_hw_ns,
                    "last_hardware_time_ns": last_hw_ns,
                }

            if manifest_path is not None:
                manifest = {
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                    "session_path": str(Path(self.session.path).resolve()),
                    "session_name": Path(self.session.path).name,
                    "sync_mode": self.sync_mode,
                    "verified_trigger_alignment": bool(self.verified),
                    "slice": {
                        "start": int(ticks.start),
                        "stop": int(ticks.stop),
                        "step": int(ticks.step),
                        "frame_count": n_frames,
                        "first_tick": int(ticks[0]),
                        "last_tick": int(ticks[-1]),
                        "start_time_s": round(self.time_seconds(ticks[0]), 6),
                        "end_time_s": round(self.time_seconds(ticks[-1]), 6),
                    },
                    "encoding": {
                        "container": container,
                        "codec": codec,
                        "ffmpeg_codec": ffmpeg_codec,
                        "lossless": is_lossless,
                        "crf": crf_val if codec_spec["supports_crf"] else None,
                        "preset": preset_val if codec_spec["supports_preset"] else None,
                        "fps_mode": fps_mode,
                        "output_fps": round(float(rate), 6),
                        "output_fps_fraction": f"{rate.numerator}/{rate.denominator}",
                    },
                    "cameras": cam_meta,
                    "missing_ticks_by_camera": missing_ticks_by_cam,
                }
                part_m = manifest_path.with_name(f".{manifest_path.name}.part")
                active_part = part_m
                part_m.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                staged_parts.append((part_m, manifest_path))
                active_part = None

            for part_p, final_p in staged_parts:
                os.replace(part_p, final_p)

            return {
                "out_dir": dest_dir,
                "files": {n: targets[n] for n in names},
                "manifest": manifest_path,
                "frame_count": n_frames,
                "output_fps": float(rate),
            }
        except Exception:
            if active_part is not None:
                active_part.unlink(missing_ok=True)
            for part_p, _ in staged_parts:
                part_p.unlink(missing_ok=True)
            raise
