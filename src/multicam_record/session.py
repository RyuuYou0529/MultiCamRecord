from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from threading import Lock
import time
import numpy as np

from .processing import display_gray8
from .schema import SCHEMA_VERSION, TIME_FIELDS


def _probe_zarr():
    try:
        import zarr
        return zarr
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Spec-Compliant Native Zarr v3 Fallback (used if OS policy blocks numcodecs)
# ---------------------------------------------------------------------------


class _NativeStoreCounter:
    def __init__(self):
        self.bytes_written = 0
        self._lock = Lock()

    def add(self, n: int) -> None:
        with self._lock:
            self.bytes_written += int(n)


class _NativeV3Attrs(dict):
    def __init__(self, node_dir: Path, node_type: str, counter: _NativeStoreCounter | None = None, extra: dict | None = None):
        self._file = node_dir / "zarr.json"
        self._node_type = node_type
        self._counter = counter
        self._extra = extra or {}
        if self._file.exists():
            doc = json.loads(self._file.read_text(encoding="utf-8"))
            super().__init__(doc.get("attributes", {}))
            self._extra = {k: v for k, v in doc.items() if k not in ("zarr_format", "node_type", "attributes")}
        else:
            super().__init__()
            self._flush()

    def _flush(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        doc = {"zarr_format": 3, "node_type": self._node_type, **self._extra, "attributes": dict(self)}
        raw = json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")
        self._file.write_bytes(raw)
        if self._counter is not None:
            self._counter.add(len(raw))

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._flush()

    def update(self, *args, **kwargs):
        super().update(*args, **kwargs)
        self._flush()


class _NativeV3Array:
    def __init__(
        self,
        arr_dir: Path,
        *,
        shape: tuple[int, ...] | None = None,
        chunks: tuple[int, ...] | None = None,
        dtype: str = "uint16",
        fill_value: int = 0,
        counter: _NativeStoreCounter | None = None,
    ):
        self._dir = arr_dir
        self._counter = counter
        meta_file = arr_dir / "zarr.json"
        if shape is not None and chunks is not None:
            self.shape = tuple(int(x) for x in shape)
            self.chunks = tuple(int(x) for x in chunks)
            self.dtype = np.dtype(dtype)
            self.fill_value = int(fill_value)
            extra = self._meta_dict()
            self.attrs = _NativeV3Attrs(arr_dir, "array", counter=counter, extra=extra)
        else:
            doc = json.loads(meta_file.read_text(encoding="utf-8"))
            self.shape = tuple(int(x) for x in doc["shape"])
            self.chunks = tuple(int(x) for x in doc["chunk_grid"]["configuration"]["chunk_shape"])
            self.dtype = np.dtype(doc["data_type"])
            self.fill_value = int(doc.get("fill_value", 0))
            self.attrs = _NativeV3Attrs(arr_dir, "array", counter=counter)

    def _meta_dict(self) -> dict:
        dt_name = str(self.dtype)
        codecs = (
            [{"name": "bytes", "configuration": {"endian": "little"}}]
            if self.dtype.itemsize > 1
            else [{"name": "bytes"}]
        )
        return {
            "shape": list(self.shape),
            "data_type": dt_name,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": list(self.chunks)}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "fill_value": self.fill_value,
            "codecs": codecs,
        }

    def resize(self, new_shape: tuple[int, ...]) -> None:
        self.shape = tuple(int(x) for x in new_shape)
        self.attrs._extra = self._meta_dict()
        self.attrs._flush()

    def _chunk_path(self, t_chunk: int) -> Path:
        suffix = "/".join(["0"] * (len(self.shape) - 1))
        rel = f"c/{t_chunk}/{suffix}" if suffix else f"c/{t_chunk}"
        return self._dir / rel

    def _read_chunk(self, t_chunk: int) -> np.ndarray:
        p = self._chunk_path(t_chunk)
        if not p.exists():
            return np.full(self.chunks, self.fill_value, dtype=self.dtype)
        return np.frombuffer(p.read_bytes(), dtype=self.dtype).reshape(self.chunks).copy()

    def _write_chunk(self, t_chunk: int, buf: np.ndarray) -> None:
        p = self._chunk_path(t_chunk)
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = np.ascontiguousarray(buf, dtype=self.dtype).tobytes()
        p.write_bytes(raw)
        if self._counter is not None:
            self._counter.add(len(raw))

    def __setitem__(self, key, values):
        arr = np.asarray(values, dtype=self.dtype)
        start, stop = key.start or 0, key.stop
        c_len = self.chunks[0]
        c_first = start // c_len
        c_last = (stop - 1) // c_len
        for c_idx in range(c_first, c_last + 1):
            c0 = c_idx * c_len
            s0 = max(start, c0)
            s1 = min(stop, c0 + c_len)
            if s0 == c0 and s1 == c0 + c_len:
                buf = arr[s0 - start : s1 - start]
            else:
                buf = self._read_chunk(c_idx)
                buf[s0 - c0 : s1 - c0] = arr[s0 - start : s1 - start]
            self._write_chunk(c_idx, buf)

    def __getitem__(self, key):
        c_len = self.chunks[0]
        if isinstance(key, int):
            buf = self._read_chunk(key // c_len)
            return buf[key % c_len]
        if isinstance(key, slice):
            start = 0 if key.start is None else key.start
            stop = self.shape[0] if key.stop is None else key.stop
            if stop <= start:
                return np.zeros((0,) + self.shape[1:], dtype=self.dtype)
            out = np.empty((stop - start,) + self.shape[1:], dtype=self.dtype)
            for c_idx in range(start // c_len, (stop - 1) // c_len + 1):
                c0 = c_idx * c_len
                s0 = max(start, c0)
                s1 = min(stop, c0 + c_len)
                buf = self._read_chunk(c_idx)
                out[s0 - start : s1 - start] = buf[s0 - c0 : s1 - c0]
            return out
        raise TypeError(f"Unsupported index: {key!r}")


class _NativeV3Group:
    def __init__(self, group_dir: Path, counter: _NativeStoreCounter | None = None):
        self._dir = group_dir
        self._counter = counter
        self.attrs = _NativeV3Attrs(group_dir, "group", counter=counter)

    def create_group(self, name: str) -> "_NativeV3Group":
        sub = self._dir / name
        sub.mkdir(parents=True, exist_ok=True)
        return _NativeV3Group(sub, counter=self._counter)

    def create_array(self, name: str, *, shape, chunks, dtype, fill_value=0, compressors=None) -> _NativeV3Array:
        sub = self._dir / name
        sub.mkdir(parents=True, exist_ok=True)
        return _NativeV3Array(sub, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill_value, counter=self._counter)

    def group_keys(self) -> list[str]:
        out = []
        if not self._dir.exists():
            return out
        for child in self._dir.iterdir():
            meta = child / "zarr.json"
            if child.is_dir() and meta.exists():
                doc = json.loads(meta.read_text(encoding="utf-8"))
                if doc.get("node_type") == "group":
                    out.append(child.name)
        return out

    def __getitem__(self, name: str):
        sub = self._dir / name
        meta = sub / "zarr.json"
        if not meta.exists():
            raise KeyError(name)
        doc = json.loads(meta.read_text(encoding="utf-8"))
        if doc.get("node_type") == "group":
            return _NativeV3Group(sub, counter=self._counter)
        return _NativeV3Array(sub, counter=self._counter)


def _make_metered_store(root, *, read_only: bool = False):
    from zarr.storage import LocalStore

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


# ---------------------------------------------------------------------------
# SessionWriter / SessionReader / Inspector
# ---------------------------------------------------------------------------


class SessionWriter:
    """Write multi-camera frames and timestamps atomically by batch."""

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
        zarr = _probe_zarr()
        use_compress = bool(compression and zarr is not None)
        if zarr is not None:
            self.store = _make_metered_store(self.path)
            self.root = zarr.open_group(store=self.store, mode="a", zarr_format=3)
        else:
            self.store = _NativeStoreCounter()
            self.root = _NativeV3Group(self.path, counter=self.store)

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
                chain_order=[c.view_name for c in configs] if sync_mode == "daisy_chain" else [],
            )
        )
        cameras = self.root.create_group("cameras")
        self.groups = {}
        self.arrays = {}
        self.counts = {}
        self.batch = min(4, initial) if planned_count > 0 else 4
        time_chunk = min(max(initial, 64), 1024) if planned_count <= 0 else min(initial, 1024)

        for cfg in configs:
            name = cfg.view_name
            group = cameras.create_group(name)
            self.groups[name] = group
            self.counts[name] = 0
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
                    "hardware_clock": "camera calendar ns since 1970",
                    "host_clock": "monotonic ns at SDK delivery",
                }
            )
            _, _, w, h = cfg.roi
            codecs = [zarr.codecs.ZstdCodec(level=1)] if (zarr is not None and use_compress) else []
            arrays = {
                "frames": group.create_array(
                    "frames",
                    shape=(initial, h, w),
                    chunks=(self.batch, h, w),
                    dtype=f"uint{cfg.bits}",
                    compressors=codecs,
                )
            }
            for field in TIME_FIELDS:
                arrays[field] = group.create_array(
                    field, shape=(initial,), chunks=(time_chunk,), dtype="int64", fill_value=-1
                )
            self.arrays[name] = arrays

    def append(self, name: str, frames: list) -> None:
        start = self.counts[name]
        end = start + len(frames)
        arrays = self.arrays[name]
        capacity, h, w = arrays["frames"].shape
        if end > capacity:
            grown = max(end, capacity * 2)
            arrays["frames"].resize((grown, h, w))
            for field in TIME_FIELDS:
                arrays[field].resize((grown,))
        arrays["frames"][start:end] = np.stack([f.pixels for f in frames])
        for field in TIME_FIELDS:
            arrays[field][start:end] = np.asarray([getattr(f, field) for f in frames], dtype="int64")
        self.groups[name].attrs["committed"] = end
        self.counts[name] = end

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
        zarr = _probe_zarr()
        if zarr is not None:
            self.root = zarr.open_group(str(path), mode="r")
        else:
            self.root = _NativeV3Group(self.path)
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
        self.sync_mode = str(attrs.get("sync_mode", "pico"))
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
            self.levels[name] = (int(grp.attrs.get("black", 0)), int(grp.attrs.get("white", 65535)))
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
        black, white = self.levels.get(name, (0, 65535))
        return display_gray8(raw, black, white)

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
