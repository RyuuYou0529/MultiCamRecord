from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from threading import Lock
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
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.root = zarr.open_group(str(path), mode="r")
        if self.root.attrs.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported session schema version")
        self.cameras = self.root["cameras"]
        chain = list(self.root.attrs.get("chain_order") or [])
        all_names = list(self.cameras.group_keys())
        if chain:
            rank = {n: i for i, n in enumerate(chain)}
            self.names = sorted(all_names, key=lambda n: (rank.get(n, 9999), n))
        else:
            self.names = sorted(all_names)

    def count(self, name: str) -> int:
        return int(self.cameras[name].attrs["committed"])

    def frame(self, name: str, index: int) -> np.ndarray:
        if not 0 <= index < self.count(name):
            raise IndexError(index)
        return self.cameras[name]["frames"][index]

    def column(self, name: str, field: str) -> np.ndarray:
        return self.cameras[name][field][: self.count(name)]


class Inspector:
    """Align multi-view recordings either by pulse trigger_id or calibrated physical timeline."""

    def __init__(self, path: str | Path, *, reader_factory=SessionReader):
        self.session = reader_factory(path)
        attrs = self.session.root.attrs
        self.sync_mode = str(attrs.get("sync_mode", "daisy_chain"))
        self.period_ns = max(1_000_000, int(attrs.get("period_us", 33_333)) * 1000)
        self.schedule = list(attrs.get("trigger_schedule") or [])
        self.variable_rate = len({int(s["period_us"]) for s in self.schedule}) > 1

        self.host_times, self.hw_times, self.triggers, self.shapes, self.levels = {}, {}, {}, {}, {}
        self.cam_period_ns = {}
        for name in self.session.names:
            grp = self.session.cameras[name]
            self.host_times[name] = self.session.column(name, "host_monotonic_ns")
            self.hw_times[name] = self.session.column(name, "hardware_time_ns")
            self.triggers[name] = self.session.column(name, "trigger_id")
            self.shapes[name] = grp["frames"].shape[1:]
            self.levels[name] = (
                int(grp.attrs.get("black", 0)),
                int(grp.attrs.get("white", 65535)),
                float(grp.attrs.get("gamma", 1.0)),
            )
            cam_fps = float(grp.attrs.get("target_fps") or attrs.get("target_fps") or 30.0)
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

    def export(self, path: str | Path, names: list[str], first: int, last: int) -> None:
        import av

        if not names or not 0 <= first <= last < self.length:
            raise ValueError("Select at least one camera and a valid tick range")
        height = max(self.shapes[n][0] for n in names)
        width = sum(self.shapes[n][1] for n in names)
        rate = Fraction(10**9, self.period_ns)
        if self.variable_rate and last > first:
            span_s = self.time_seconds(last) - self.time_seconds(first)
            if span_s > 0:
                rate = Fraction(round((last - first) * 1000), max(1, round(span_s * 1000)))
        dest = Path(path)
        with dest.open("xb") as fh:
            try:
                with av.open(fh, "w", format="mp4") as movie:
                    video = movie.add_stream("libx264", rate=rate)
                    video.width = width + width % 2
                    video.height = height + height % 2
                    video.pix_fmt = "yuv420p"
                    for tick in range(first, last + 1):
                        canvas = np.zeros((video.height, video.width), dtype=np.uint8)
                        x = 0
                        for name in names:
                            h, w = self.shapes[name]
                            img8 = self.display_image(name, tick)
                            if img8 is not None:
                                canvas[:h, x : x + w] = img8
                            x += w
                        for packet in video.encode(av.VideoFrame.from_ndarray(canvas, format="gray")):
                            movie.mux(packet)
                    for packet in video.encode():
                        movie.mux(packet)
            except Exception:
                fh.close()
                dest.unlink(missing_ok=True)
                raise
