from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as wait_futures
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Full, Queue
import re
from threading import Event, Lock, Thread
import time

import numpy as np

from .diagnostics import DIAG
from .processing import mono8_lut, process_frame
from .schema import RecordingSettings, SyncSettings, clamp_fps
from .sync import Pico, create_sync_controller, period_from_fps, stop_handles_safely


class FrameBuffer(Queue):
    """Byte-bounded queue for pending disk writes."""

    def __init__(self, capacity_bytes: int):
        super().__init__()
        self.capacity = max(1, int(capacity_bytes))
        self.used = 0
        self.peak = 0

    def _put(self, entry):
        size = entry[2] if entry is not None else 0
        if entry is not None and self.used + size > self.capacity:
            raise Full
        super()._put(entry)
        self.used += size
        self.peak = max(self.used, self.peak)

    def _get(self):
        entry = super()._get()
        if entry is not None:
            self.used -= entry[2]
        return entry


def build_session_path(
    folder: str | Path,
    prefix: str = "",
    *,
    check_exists: bool = True,
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clean = re.sub(r"[^\w\-]+", "_", (prefix or "").strip()).strip("_")
    base = f"{clean}_{stamp}" if clean else stamp
    root = Path(folder)
    candidate = root / f"{base}.zarr"
    if not check_exists:
        return candidate
    idx = 2
    while candidate.exists():
        candidate = root / f"{base}_{idx}.zarr"
        idx += 1
    return candidate


class AcquisitionEngine:
    """
    Unified worker for Live Preview and Recording across all 4 sync modes.
    Operates on open camera handles without closing them on stop.
    """

    def __init__(
        self,
        handles: list,
        sync: SyncSettings,
        recording: RecordingSettings | None = None,
        *,
        session_path: Path | None = None,
        pico_factory=Pico,
        writer_factory=None,
        frame_hook=None,
    ):
        if not handles:
            raise ValueError("Activate at least one camera")
        self.handles = list(handles)
        if sync.mode == "daisy_chain":
            self.handles.sort(key=lambda h: (h.config.chain_order, h.serial))
        self.sync = SyncSettings(
            mode=sync.mode,
            fps=clamp_fps(sync.fps),
            pico_port=sync.pico_port,
            pulse_us=int(sync.pulse_us),
            pico_channels=list(sync.pico_channels),
        )
        self.recording = recording
        self.preview = recording is None
        self.path = None
        if not self.preview:
            if not recording.folder.strip():
                raise ValueError("Choose an output directory")
            if recording.seconds < 0:
                raise ValueError("Duration must be non-negative")
            self.path = session_path or build_session_path(recording.folder, recording.prefix)

        self.period_us = period_from_fps(self.sync.fps) if self.sync.mode != "independent" else 33_333
        self.target_pulses = (
            max(1, round(recording.seconds * self.sync.fps))
            if (not self.preview and self.sync.mode != "independent" and recording.seconds > 0)
            else 0
        )

        buf_gib = recording.buffer_gib if recording else 0.5
        self.buffer = FrameBuffer(int(buf_gib * 2**30))
        if not self.preview:
            min_needed = sum(
                h.config.roi[2] * h.config.roi[3] * max(1, int(h.config.bits) // 8)
                for h in self.handles
            )
            if self.buffer.capacity < min_needed:
                raise ValueError("RAM buffer must fit at least one frame per active camera")
        for h in self.handles:
            if h.config.bits == 8:
                mono8_lut(h.config.black, h.config.white, h.config.gamma)

        self._pico_factory = pico_factory
        self._writer_factory = writer_factory
        self._frame_hook = frame_hook
        self._ctrl = None
        self._lock = Lock()
        self._clock_started = False
        self._stopping = False
        self.rate_changed = False
        self.cancel = Event()

        names = [h.config.view_name for h in self.handles]
        self.latest: dict[str, object] = {}
        self.received = {n: 0 for n in names}
        self.committed = {n: 0 for n in names}
        self.dropped = {n: 0 for n in names}
        self.retried = {n: 0 for n in names}
        self.live_fps = {n: 0.0 for n in names}
        self.stalled: dict[str, float] = {}
        self.last_cam_frame_ns = {n: 0 for n in names}
        self.errors: dict[str, str] = {}
        self.pulses_sent = 0
        self.pending_bytes = 0
        self.schedule: list[dict] = []
        self.events: list[dict] = []
        self.store = None
        self.origin_ns = 0
        self.last_frame_ns = 0
        self.state = "Preparing"
        self.error = ""
        self.thread: Thread | None = None

    @property
    def active(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def start(self) -> None:
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.cancel.set()

    def _log_event(self, event: str, **details) -> None:
        self.events.append(
            {"utc": datetime.now(timezone.utc).isoformat(), "event": event, **details}
        )

    def update_sync(self, *, fps: int | None = None, pulse_us: int | None = None, channels=None) -> None:
        if self.sync.mode == "independent":
            return
        with self._lock:
            new_fps = self.sync.fps if fps is None else clamp_fps(fps)
            new_period = period_from_fps(new_fps)
            new_high = self.sync.pulse_us if pulse_us is None else int(pulse_us)
            new_ch = self.sync.pico_channels if channels is None else list(channels)
            if self._ctrl is not None and self._clock_started and not self._stopping:
                self._ctrl.update_rate(new_fps, pulse_us=new_high, channels=new_ch)
                self.schedule.append(
                    dict(
                        host_monotonic_ns=time.monotonic_ns(),
                        period_us=new_period,
                        pulse_us=new_high,
                    )
                )
                self._log_event("rate_updated", fps=new_fps, period_us=new_period)
            if new_period != self.period_us:
                self.rate_changed = True
            self.sync.fps = new_fps
            self.sync.pulse_us = new_high
            self.sync.pico_channels = new_ch
            self.period_us = new_period

    def run(self) -> None:
        stop_readers = Event()
        writer_failed = Event()
        issues = Queue()
        readers: list[Thread] = []
        writer = None
        disk_thread: Thread | None = None
        ctrl = None

        def capture_loop(handle) -> None:
            name = handle.config.view_name
            last_thumb_ns = 0
            fps_stamp, fps_count = time.monotonic(), 0
            seq_idx = 0
            try:
                while not stop_readers.is_set():
                    want_img = (not self.preview) or ((time.monotonic_ns() - last_thumb_ns) >= 45_000_000)
                    delta, frame = handle.read_frame(want_image=want_img)
                    if not delta:
                        continue
                    self.received[name] += delta
                    now_ns = time.monotonic_ns()
                    self.last_frame_ns = now_ns
                    self.last_cam_frame_ns[name] = now_ns
                    now = time.monotonic()
                    if now - fps_stamp >= 0.4:
                        self.live_fps[name] = (self.received[name] - fps_count) / (now - fps_stamp)
                        fps_stamp, fps_count = now, self.received[name]
                    if frame is None:
                        continue
                    if ctrl is not None:
                        frame.trigger_id = ctrl.assign_trigger_id(name, seq_idx, frame)
                        if frame.trigger_id == 0:
                            self.received[name] = max(0, self.received[name] - 1)
                            continue
                    seq_idx += 1
                    raw_pixels = (
                        self._frame_hook(frame.pixels, handle.config)
                        if self._frame_hook is not None
                        else frame.pixels
                    )
                    if not self.preview:
                        saved_pixels = process_frame(raw_pixels, handle.config)
                        frame.pixels = saved_pixels
                        self.buffer.put_nowait((name, frame, saved_pixels.nbytes))
                    if frame.host_monotonic_ns - last_thumb_ns >= 45_000_000:
                        # Keep raw sensor pixels for live display, histogram, and idempotent Auto Levels
                        self.latest[name] = raw_pixels
                        last_thumb_ns = frame.host_monotonic_ns
            except Full:
                issues.put(f"{name}: RAM buffer overflow")
            except Exception as exc:
                if self.preview:
                    self.errors[name] = str(exc)
                else:
                    issues.put(f"{name}: {exc}")

        def disk_loop() -> None:
            pending = {h.config.view_name: [] for h in self.handles}
            pending_sz = {h.config.view_name: 0 for h in self.handles}
            # Overlap CPU Zstd compression of one camera's shard with disk/NAS I/O of another
            io_workers = min(2, max(1, len(self.handles)))
            in_flight: dict = {}  # Future -> (name, batch_bytes)
            in_flight_cams: set[str] = set()

            def _write_shard(cam_name: str, frames_batch: list) -> tuple[str, int, float]:
                t_w0 = time.perf_counter()
                writer.append(cam_name, frames_batch)
                return cam_name, writer.counts[cam_name], time.perf_counter() - t_w0

            def _reap(block: bool = False) -> None:
                if not in_flight:
                    return
                if block:
                    done, _ = wait_futures(in_flight.keys(), return_when=FIRST_COMPLETED)
                else:
                    done = [f for f in list(in_flight.keys()) if f.done()]
                for fut in done:
                    cam_name, b_sz = in_flight.pop(fut)
                    in_flight_cams.discard(cam_name)
                    _, committed_n, dt_w = fut.result()
                    if dt_w > 2.50:
                        DIAG.anomaly(
                            f"slow_disk_{cam_name}",
                            "disk",
                            f"Slow shard write on {cam_name}: {dt_w*1000:.1f} ms",
                            buf_mib=round((self.buffer.used + self.pending_bytes) / 2**20, 1),
                        )
                    self.committed[cam_name] = committed_n
                    self.pending_bytes = max(0, self.pending_bytes - b_sz)

            def _submit(pool: ThreadPoolExecutor, cam_name: str) -> None:
                batch = pending[cam_name]
                if not batch:
                    return
                while len(in_flight) >= io_workers or cam_name in in_flight_cams:
                    _reap(block=True)
                frames_out = list(batch)
                batch_bytes = pending_sz[cam_name]
                batch.clear()
                pending_sz[cam_name] = 0
                fut = pool.submit(_write_shard, cam_name, frames_out)
                in_flight[fut] = (cam_name, batch_bytes)
                in_flight_cams.add(cam_name)

            try:
                with ThreadPoolExecutor(max_workers=io_workers, thread_name_prefix="mc-disk") as pool:
                    while True:
                        entry = self.buffer.get()
                        _reap(block=False)
                        if entry is None:
                            break
                        name, frame, fbytes = entry
                        batch = pending[name]
                        batch.append(frame)
                        pending_sz[name] += fbytes
                        self.pending_bytes += fbytes
                        self.buffer.peak = max(self.buffer.peak, self.buffer.used + self.pending_bytes)
                        if len(batch) >= writer.batch:
                            _submit(pool, name)
                    for name in list(pending.keys()):
                        if pending[name]:
                            _submit(pool, name)
                    while in_flight:
                        _reap(block=True)
            except Exception as exc:
                issues.put(f"Write failed: {exc}")
                writer_failed.set()

        try:
            ctrl = create_sync_controller(self.sync, pico_factory=self._pico_factory)
            ctrl.prepare(self.handles, preview=self.preview)
            DIAG.set_streaming_active(True)
            ctrl.start_streams(self.handles, preview=self.preview)

            if not self.preview:
                configs = [h.config for h in self.handles]
                est_fps = (
                    max((c.target_fps for c in configs), default=30)
                    if self.sync.mode == "independent"
                    else self.sync.fps
                )
                planned = (
                    max(1, round(self.recording.seconds * est_fps))
                    if self.recording.seconds > 0
                    else 0
                )
                writer_cls = self._writer_factory
                if writer_cls is None:
                    from .session import SessionWriter
                    writer_cls = SessionWriter
                writer = writer_cls(
                    self.path,
                    configs,
                    sync_mode=self.sync.mode,
                    target_fps=est_fps,
                    planned_count=planned,
                    period_us=self.period_us,
                    pulse_us=self.sync.pulse_us,
                    compression=self.recording.compression,
                    prefix=self.recording.prefix,
                )
                self.store = writer.store
                writer.root.attrs["buffer_capacity_bytes"] = self.buffer.capacity
                for h in self.handles:
                    writer.groups[h.config.view_name].attrs["camera_configuration"] = h.actual_raw
                self._log_event(
                    "session_started",
                    sync_mode=self.sync.mode,
                    fps=est_fps,
                    cameras={
                        h.config.view_name: {
                            "serial": h.serial,
                            "exposure_ms": round(h.config.effective_exposure_ms, 3),
                            "ceiling_fps": round(h.config.estimated_fps or 0.0, 2),
                            "bits": h.config.bits,
                        }
                        for h in self.handles
                    },
                )
                disk_thread = Thread(target=disk_loop, daemon=True)
                disk_thread.start()

            for h in self.handles:
                t = Thread(target=capture_loop, args=(h,), daemon=True)
                t.start()
                readers.append(t)

            with self._lock:
                self._ctrl = ctrl
                if not self.cancel.is_set():
                    self._clock_started = True
                    ctrl.start_clock(self.target_pulses if not self.preview else 0)
                    if self.sync.mode != "independent":
                        self.schedule.append(
                            dict(
                                host_monotonic_ns=time.monotonic_ns(),
                                period_us=self.period_us,
                                pulse_us=self.sync.pulse_us,
                            )
                        )

            if not self._clock_started:
                self.state = "Stopped"
                return

            self.origin_ns = time.monotonic_ns()
            self.last_frame_ns = self.origin_ns
            for h in self.handles:
                self.last_cam_frame_ns[h.config.view_name] = self.origin_ns
            self.stalled.clear()
            if writer is not None:
                writer.root.attrs["capture_origin_ns"] = self.origin_ns

            self.state = "Live" if self.preview else "Recording"
            DIAG.info(
                "engine",
                f"{self.state} started ({self.sync.mode} @ {self.sync.fps} Hz)",
                cameras=[h.config.view_name for h in self.handles],
                path=str(self.path) if self.path else None,
            )
            max_cycle_s = max(
                ((h.config.effective_delay_ms + h.config.effective_exposure_ms) / 1000.0 for h in self.handles),
                default=0.05,
            )
            quiet_window_s = max(0.35, 0.25 + max_cycle_s * 2)
            drain_deadline = None
            next_hb_t = time.monotonic() + (30.0 if self.preview else 10.0)

            while issues.empty():
                idle, count, missed = ctrl.status()
                self.pulses_sent = count
                for k, v in missed.items():
                    self.dropped[k] = v
                ctrl_retried = getattr(ctrl, "_retried", None)
                if ctrl_retried:
                    for k, v in dict(ctrl_retried).items():
                        self.retried[k] = v

                now_m = time.monotonic()
                if not self._stopping:
                    stall_threshold_s = max(3.0, max_cycle_s * 5.0)
                    rig_running = (
                        self.sync.mode == "independent"
                        or self.pulses_sent >= 3
                        or any(v >= 3 for v in self.received.values())
                    )
                    if rig_running:
                        now_ns = time.monotonic_ns()
                        for h in self.handles:
                            name = h.config.view_name
                            last_ns = self.last_cam_frame_ns.get(name, self.origin_ns) or self.origin_ns
                            quiet_s = (now_ns - last_ns) / 1e9
                            if quiet_s >= stall_threshold_s:
                                self.stalled[name] = round(quiet_s, 1)
                                self.live_fps[name] = 0.0
                                DIAG.anomaly(
                                    f"stall_{name}",
                                    "camera",
                                    f"{name} ({h.serial}) stalled: no new frames for {quiet_s:.1f}s "
                                    f"(rx={self.received[name]}, pulses={self.pulses_sent})",
                                    view=name,
                                    serial=h.serial,
                                    rx=self.received[name],
                                    pulses=self.pulses_sent,
                                )
                            elif name in self.stalled:
                                self.stalled.pop(name, None)

                if now_m >= next_hb_t:
                    next_hb_t = now_m + (30.0 if self.preview else 10.0)
                    DIAG.info(
                        "heartbeat",
                        f"{self.state} heartbeat",
                        pulses=self.pulses_sent,
                        rx=dict(self.received),
                        saved=dict(self.committed) if not self.preview else None,
                        drop=dict(self.dropped),
                        buf_mib=round(self.buffer.used / 2**20, 1) if not self.preview else None,
                    )

                if self.preview:
                    if not any(t.is_alive() for t in readers):
                        raise RuntimeError(f"Live stopped: {self.errors}")
                    if self.cancel.wait(0.015):
                        break
                    continue

                elapsed_s = (time.monotonic_ns() - self.origin_ns) / 1e9
                target_done = (
                    self.sync.mode != "independent"
                    and not self.rate_changed
                    and self.target_pulses > 0
                    and count >= self.target_pulses
                )
                use_pulse_target = (
                    self.sync.mode != "independent"
                    and not self.rate_changed
                    and self.target_pulses > 0
                )
                duration_limit_s = (self.recording.seconds + 1.5) if use_pulse_target else self.recording.seconds
                duration_done = self.recording.seconds > 0 and elapsed_s >= duration_limit_s

                if (self.cancel.is_set() or duration_done or target_done) and not self._stopping:
                    with self._lock:
                        self._stopping = True
                        self.pulses_sent = ctrl.stop_clock()
                    if self.sync.mode == "independent":
                        break
                    drain_deadline = time.monotonic() + (
                        0.45 if self.cancel.is_set() else max(2.0, 0.8 + max_cycle_s * 2)
                    )

                if self._stopping and self.sync.mode != "independent":
                    expected = {
                        n: max(0, self.pulses_sent - self.dropped.get(n, 0)) for n in self.received
                    }
                    head_ready = getattr(ctrl, "_head_drained", True)
                    if head_ready and self.pulses_sent > 0 and all(self.received[n] >= expected[n] for n in self.received):
                        break
                    since_last_frame_s = (time.monotonic_ns() - self.last_frame_ns) / 1e9
                    limit_quiet = 0.12 if self.cancel.is_set() else quiet_window_s
                    if since_last_frame_s >= limit_quiet or (
                        drain_deadline is not None and time.monotonic() >= drain_deadline
                    ):
                        break

                time.sleep(0.015)

        except Exception as exc:
            self.state, self.error = "Interrupted", str(exc)
        finally:
            prev_state = self.state
            self.state = "Finalizing"
            with self._lock:
                self._stopping = True
                self._ctrl = None
            if ctrl is not None:
                try:
                    if self._clock_started:
                        final_sent = ctrl.stop_clock()
                        if final_sent:
                            self.pulses_sent = final_sent
                except Exception as exc:
                    if not self.error:
                        self.error = str(exc)
            stop_readers.set()
            for t in readers:
                t.join(timeout=2.0)
            if ctrl is not None:
                try:
                    ctrl.stop_streams(self.handles)
                except Exception:
                    pass
                ctrl.close()
            else:
                stop_handles_safely(self.handles)

            if disk_thread is not None:
                self.buffer.put(None)
                last_progress = (sum(self.committed.values()), self.buffer.used, self.pending_bytes)
                last_progress_t = time.monotonic()
                while disk_thread.is_alive() and not writer_failed.is_set():
                    disk_thread.join(timeout=1.0)
                    cur_progress = (sum(self.committed.values()), self.buffer.used, self.pending_bytes)
                    if cur_progress != last_progress:
                        last_progress = cur_progress
                        last_progress_t = time.monotonic()
                    elif time.monotonic() - last_progress_t >= 60.0:
                        DIAG.warning(
                            "disk",
                            "Disk writer stalled during finalization; stopping drain after 60s without progress",
                            buf_mib=round((self.buffer.used + self.pending_bytes) / 2**20, 1),
                        )
                        break
                if writer_failed.is_set() or disk_thread.is_alive():
                    while True:
                        try:
                            self.buffer.get_nowait()
                        except Empty:
                            break

            if not issues.empty() and not self.error:
                self.error = issues.get()

            if writer is not None and self.sync.mode == "daisy_chain" and len(self.handles) > 1:
                # If PCO_RecorderStopRecord halted Master mid-exposure right after SMA #4 rose,
                # trim any trailing Slave frame beyond Master's authoritative pulse count.
                head_name = self.handles[0].config.view_name
                head_n = writer.counts.get(head_name, 0)
                if head_n > 0:
                    self.pulses_sent = head_n
                    for h in self.handles[1:]:
                        sname = h.config.view_name
                        sn = writer.counts.get(sname, 0)
                        if sn > 0:
                            if hasattr(writer, "buffered_column"):
                                tids = writer.buffered_column(sname, "trigger_id")
                            else:
                                tids = writer.arrays[sname]["trigger_id"][:sn]
                            keep_n = int(np.sum(tids <= head_n))
                            if keep_n < sn:
                                writer.counts[sname] = keep_n
                                self.committed[sname] = keep_n
                                self.received[sname] = min(self.received[sname], keep_n)

            if self.sync.mode != "independent" and not self.preview and self.pulses_sent > 0:
                for n, saved_n in self.committed.items():
                    self.dropped[n] = max(self.dropped.get(n, 0), max(0, self.pulses_sent - saved_n))

            if self.error or prev_state == "Interrupted":
                self.state = "Interrupted"
            elif self.cancel.is_set() and (self.preview or (self.recording and self.recording.seconds > 0)):
                self.state = "Stopped"
            else:
                self.state = "Complete"

            if writer is not None:
                try:
                    retried = getattr(ctrl, "_retried", None) if ctrl is not None else None
                    pico_tel = ctrl.telemetry() if (ctrl is not None and hasattr(ctrl, "telemetry")) else None
                    self._log_event(
                        "session_finished",
                        state=self.state.lower(),
                        pulses_sent=self.pulses_sent,
                        received=dict(self.received),
                        committed=dict(self.committed),
                        dropped=dict(self.dropped),
                        retried=dict(retried) if retried else {},
                        pico=pico_tel,
                        buffer_peak_mib=round(self.buffer.peak / 2**20, 2),
                        error=self.error,
                    )
                    for h in self.handles:
                        writer.groups[h.config.view_name].attrs.update(
                            {
                                "black": int(h.config.black),
                                "white": int(h.config.white),
                                "gamma": float(h.config.gamma),
                            }
                        )
                    writer.root.attrs["buffer_peak_bytes"] = self.buffer.peak
                    if pico_tel:
                        writer.root.attrs["pico"] = pico_tel
                    writer.finish(
                        self.state.lower(),
                        self.error,
                        self.pulses_sent,
                        schedule=self.schedule if self.sync.mode != "independent" else None,
                        received=self.received,
                        dropped=self.dropped,
                        events=self.events,
                    )
                except Exception as exc:
                    self.state, self.error = "Interrupted", f"Finalization failed: {exc}"
                DIAG.write_session_diagnostics(self.path, self)

            DIAG.set_streaming_active(False)
            if self.error:
                DIAG.error("engine", f"Session ended ({self.state}): {self.error}")
            else:
                DIAG.info(
                    "engine",
                    f"{'Live' if self.preview else 'Recording'} finished ({self.state})",
                    pulses=self.pulses_sent,
                    saved=dict(self.committed) if not self.preview else None,
                    drop=dict(self.dropped) if not self.preview else None,
                )
