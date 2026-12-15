from collections import deque
import ctypes
import sys
from threading import Condition, Event, Lock, Thread
import time
import serial

from .diagnostics import DIAG
from .schema import (
    DEFAULT_MARKER_US,
    MAX_FPS,
    MAX_MARKER_US,
    MIN_FPS,
    MIN_MARKER_US,
    clamp_fps,
    compute_shared_auto_exposure_s,
)

MIN_HZ = MIN_FPS
MAX_HZ = MAX_FPS
MIN_PERIOD_US = 1_000
MAX_PERIOD_US = 60_000_000
MIN_PHASE_US = 20


def validate_marker_pulse(marker_us: int) -> int:
    val = int(marker_us)
    if val != 0 and not (MIN_MARKER_US <= val <= MAX_MARKER_US):
        raise ValueError(f"GP6 marker pulse width must be {MIN_MARKER_US}–{MAX_MARKER_US} µs")
    return val


def period_from_fps(fps: int | float) -> int:
    hz = int(round(fps))
    if not MIN_HZ <= hz <= MAX_HZ:
        raise ValueError(f"Frame rate must be {MIN_HZ}–{MAX_HZ} Hz")
    return round(1_000_000 / hz)


def validate_pico_trigger(period: int, high: int, slots=None) -> int:
    if not MIN_PERIOD_US <= period <= MAX_PERIOD_US:
        raise ValueError(f"Trigger period {period} µs out of range")
    if not MIN_PHASE_US <= high <= period - MIN_PHASE_US:
        raise ValueError(f"Pulse width must be {MIN_PHASE_US}–{period - MIN_PHASE_US} µs")
    if slots is None:
        return 0
    unique = sorted(set(slots))
    if not unique or any(s not in range(1, 6) for s in unique):
        raise ValueError("Enable at least one GPIO channel (GP1–GP5)")
    return sum(1 << (s - 1) for s in unique)


class _WinTimerResolution:
    """Request 1 ms OS scheduler granularity on Windows during software pacing."""

    def __enter__(self):
        self._active = False
        if sys.platform == "win32":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                self._active = True
            except Exception:
                pass
        return self

    def __exit__(self, *exc):
        if self._active:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass


def _elevate_thread_priority() -> None:
    """Elevate pacing/trigger worker thread priority on Windows to avoid 15 ms UI preemptions."""
    if sys.platform == "win32":
        try:
            # THREAD_PRIORITY_HIGHEST = 2
            ctypes.windll.kernel32.SetThreadPriority(
                ctypes.windll.kernel32.GetCurrentThread(), 2
            )
        except Exception:
            pass


def _min_safe_gap_ns(handles, period_ns: int) -> int:
    """
    Compute minimum post-trigger recovery gap so a genuine OS stall never fires a doomed catch-up beat,
    while capping strictly below period_ns (<= 97%) so sub-millisecond spin-wait jitter snaps back
    onto the exact phase-locked nanosecond grid without cumulative drift.
    """
    busy_ns = 0
    for h in handles:
        cfg = h.config
        base_s = (1.0 / cfg.estimated_fps) if (cfg.estimated_fps and cfg.estimated_fps > 0) else 0.025
        exp_s = max(0.0, float(cfg.effective_exposure_ms) / 1000.0)
        busy_ns = max(busy_ns, int((base_s + exp_s + 0.0008) * 1e9))
    max_cap_ns = int(period_ns * 0.97)
    return min(max_cap_ns, max(busy_ns, int(period_ns * 0.85)))


def _sleep_until_ns(deadline_ns: int, stop_event: Event) -> bool:
    """Two-stage wait: coarse sleep until 1.5 ms before deadline, then spin-wait."""
    while not stop_event.is_set():
        rem_ns = deadline_ns - time.perf_counter_ns()
        if rem_ns <= 0:
            return True
        if rem_ns > 2_000_000:
            if stop_event.wait(min(0.02, (rem_ns - 1_500_000) / 1e9)):
                return False
        else:
            while time.perf_counter_ns() < deadline_ns:
                if stop_event.is_set():
                    return False
            return True
    return False


def _force_trigger_with_retry(
    handle,
    stop_event: Event,
    beat_deadline_ns: int,
    max_window_ns: int = 1_500_000,
) -> tuple[bool, int]:
    """
    Send USB software trigger; if sensor readout still has < 1.5 ms remaining,
    poll at 450 µs intervals (yielding the GIL via time.sleep(0)) strictly bounded
    to beat_deadline_ns + 1.5 ms so USB control calls neither flood SC2_Cam nor push
    the next frame's completion past the following beat.
    """
    try:
        if handle.force_trigger():
            return True, 0
    except Exception:
        return False, 0

    cap_ns = beat_deadline_ns + max_window_ns
    attempt = 0
    while not stop_event.is_set() and time.perf_counter_ns() < cap_ns:
        attempt += 1
        target_ns = min(cap_ns, time.perf_counter_ns() + 450_000)
        while time.perf_counter_ns() < target_ns:
            if stop_event.is_set():
                return False, attempt
            time.sleep(0)
        if time.perf_counter_ns() > cap_ns:
            break
        try:
            if handle.force_trigger():
                return True, attempt
        except Exception:
            return False, attempt
    return False, attempt


# ---------------------------------------------------------------------------
# Pico Hardware Trigger Protocol
# ---------------------------------------------------------------------------


class Pico:
    def __init__(self, port: str, *, serial_factory=serial.Serial):
        self._lock = Lock()
        self.port_name = str(port)
        self.firmware = ""
        self.supports_marker = False
        self._last_status_state: str | None = None
        self._next_status_debug_t = 0.0
        t0 = time.perf_counter()
        self.port = serial_factory(port, 115200, timeout=2, write_timeout=2)
        try:
            self.port.reset_input_buffer()
            fw = self.command("PING")
            if fw not in ("MULTICAM5", "MULTICAM6"):
                raise ValueError(f"Unexpected Pico firmware '{fw}' (expected MULTICAM6/MULTICAM5)")
            self.firmware = fw
            self.supports_marker = fw == "MULTICAM6"
            DIAG.info(
                "pico",
                f"Connected {self.port_name} ({self.firmware})",
                port=self.port_name,
                firmware=self.firmware,
                marker_pin="GP6" if self.supports_marker else None,
                connect_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            DIAG.error("pico", f"Connect failed on {self.port_name}: {exc}")
            self.close()
            raise

    def command(self, text: str, *, log_debug: bool = True) -> str:
        with self._lock:
            t0 = time.perf_counter()
            self.port.write((text + "\n").encode("ascii"))
            reply = self.port.readline().decode("ascii", errors="replace").strip()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not reply.startswith("OK "):
                verb = text.split()[0]
                DIAG.error(
                    "pico",
                    f"Command failed: {text} -> {reply or 'no response'}",
                    port=self.port_name,
                    rtt_ms=round(dt_ms, 2),
                )
                raise RuntimeError(f"Pico {verb}: {reply or 'no response'}")
            if log_debug:
                DIAG.debug(
                    "pico",
                    f"TX '{text}' -> RX '{reply}' ({dt_ms:.2f} ms)",
                    port=self.port_name,
                )
            return reply[3:]

    def ensure_idle(self, timeout: float = 2.0) -> int:
        idle, count = self.status()
        if idle:
            return count
        DIAG.debug("pico", f"Stopping active Pico on {self.port_name} (sent={count})")
        self.stop()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            idle, count = self.status()
            if idle:
                return count
            time.sleep(0.02)
        DIAG.error("pico", f"Pico on {self.port_name} did not return to idle within {timeout:.1f}s")
        raise TimeoutError("Pico did not return to idle")

    def start(self, period: int, high: int, count: int, slots, *, marker_us: int = 0) -> None:
        mask = validate_pico_trigger(period, high, slots)
        marker_us = validate_marker_pulse(marker_us)
        if not 0 <= count < 0xFFFFFFFF:
            raise ValueError("Pulse count out of range")
        if marker_us > 0 and not self.supports_marker:
            DIAG.warning(
                "pico",
                f"{self.port_name} runs legacy {self.firmware}; flash MULTICAM6 .uf2 for GP6 start/end markers",
                port=self.port_name,
                firmware=self.firmware,
            )
            cmd = f"START {period} {high} {count} {mask}"
        elif marker_us > 0:
            cmd = f"START {period} {high} {count} {mask} {marker_us}"
        else:
            cmd = f"START {period} {high} {count} {mask}"
        self.command(cmd)
        self._last_status_state = "RUNNING"
        self._next_status_debug_t = time.monotonic() + 1.0

    def update(self, period: int, high: int, slots) -> None:
        mask = validate_pico_trigger(period, high, slots)
        self.command(f"SET {period} {high} {mask}")

    def pulse_marker(self, pulse_us: int = DEFAULT_MARKER_US) -> int:
        pulse_us = validate_marker_pulse(pulse_us)
        if pulse_us <= 0:
            raise ValueError(f"GP6 marker pulse width must be {MIN_MARKER_US}–{MAX_MARKER_US} µs")
        if not self.supports_marker:
            raise RuntimeError(
                f"Pico firmware is {self.firmware}; flash firmware/pico/build/multicam_trigger.uf2 (MULTICAM6) for GP6 marker"
            )
        reply = self.command(f"MARKER {pulse_us}")
        parts = reply.split()
        emitted = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else pulse_us
        DIAG.info("pico", f"Test marker pulse sent on GP6 ({emitted} us)", port=self.port_name, pulse_us=emitted)
        return emitted

    def debug_info(self) -> dict:
        if not self.supports_marker:
            idle, count = self.status()
            return {"state": "IDLE" if idle else "RUNNING", "sent": count, "firmware": self.firmware}
        raw = self.command("DEBUG")
        parsed: dict = {"firmware": self.firmware}
        for tok in raw.split():
            if "=" not in tok:
                continue
            k, v = tok.split("=", 1)
            parsed[k] = int(v) if v.isdigit() else v
        return parsed

    def status(self) -> tuple[bool, int]:
        reply = self.command("STATUS", log_debug=False)
        state, count_s = reply.split()
        count = int(count_s)
        now = time.monotonic()
        if state != self._last_status_state or now >= self._next_status_debug_t:
            self._last_status_state = state
            self._next_status_debug_t = now + 1.0
            DIAG.debug("pico", f"STATUS {state} sent={count}", port=self.port_name)
        return state == "IDLE", count

    def stop(self) -> None:
        self.command("STOP")

    def close(self) -> None:
        with self._lock:
            self.port.close()
            DIAG.debug("pico", f"Closed serial port {self.port_name}")


class PicoRunner:
    """Standalone bench-testing pulse runner."""

    def __init__(self, port: str, *, fps: int, pulse_us: int = 100, slots=(1,), count: int = 0,
                 serial_factory=serial.Serial):
        if not port:
            raise ValueError("Select a serial port")
        fps = clamp_fps(fps)
        period = period_from_fps(fps)
        validate_pico_trigger(period, int(pulse_us), slots)
        self.port_name = port
        self._serial_factory = serial_factory
        self._lock = Lock()
        self._pico = None
        self._started = False
        self._stopping = False
        self.cancel = Event()
        self.fps = fps
        self.period = period
        self.high = int(pulse_us)
        self.slots = sorted(set(slots))
        self.count = int(count)
        self.sent = 0
        self.state = "Connecting"
        self.error = ""
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    @property
    def active(self) -> bool:
        return self.thread.is_alive()

    def update(self, *, fps=None, pulse_us=None, slots=None) -> None:
        with self._lock:
            new_fps = self.fps if fps is None else clamp_fps(fps)
            new_period = period_from_fps(new_fps)
            new_high = self.high if pulse_us is None else int(pulse_us)
            new_slots = self.slots if slots is None else sorted(set(slots))
            validate_pico_trigger(new_period, new_high, new_slots)
            if self._pico is not None and self._started and not self._stopping:
                self._pico.update(new_period, new_high, new_slots)
            self.fps, self.period, self.high, self.slots = new_fps, new_period, new_high, new_slots

    def stop(self, wait: bool = False) -> None:
        self.cancel.set()
        if wait and self.thread.is_alive():
            self.thread.join(timeout=3.0)

    def _run(self) -> None:
        pico = None
        try:
            pico = Pico(self.port_name, serial_factory=self._serial_factory)
            pico.ensure_idle()
            with self._lock:
                if self.cancel.is_set():
                    self.state = "Stopped"
                    return
                self._pico = pico
                pico.start(self.period, self.high, self.count, self.slots)
                self._started = True
                self.state = "Running"
                DIAG.info(
                    "pico",
                    f"Bench pulse output started ({self.fps} Hz)",
                    port=self.port_name,
                    slots=[f"GP{s}" for s in self.slots],
                    pulse_us=self.high,
                )
            while not self.cancel.is_set():
                idle, count = pico.status()
                self.sent = count
                if idle:
                    self.state = "Complete"
                    DIAG.info("pico", f"Bench pulse output complete (sent={self.sent})", port=self.port_name)
                    return
                self.cancel.wait(0.05)
            with self._lock:
                self._stopping = True
            self.sent = pico.ensure_idle()
            self.state = "Stopped"
            DIAG.info("pico", f"Bench pulse output stopped (sent={self.sent})", port=self.port_name)
        except Exception as exc:
            self.state, self.error = "Error", str(exc)
            DIAG.error("pico", f"Bench pulse output error: {exc}", port=self.port_name)
        finally:
            with self._lock:
                self._pico = None
                self._started = False
            if pico is not None:
                try:
                    if not self._stopping and not self.error:
                        pico.ensure_idle(timeout=1.0)
                except Exception:
                    pass
                pico.close()


# ---------------------------------------------------------------------------
# Automatic SMA Daisy-Chain Topology Probe
# ---------------------------------------------------------------------------


def detect_daisy_chain(handles) -> tuple[list[str], list[list[str]], str]:
    """
    Probe physical SMA #4 (Status Expos) -> SMA #1 (Exp Trig In) connections.
    Supports linear daisy chains, 1-to-N star splitters, and hybrid trees.
    Returns (ordered_serials, groups, message).
    """
    if not handles:
        return [], [], "No cameras online"
    if len(handles) == 1:
        s = handles[0].serial
        return [s], [[s]], f"Single camera online: {handles[0].config.view_name} ({s})"

    names = {h.serial: f"{h.config.view_name} ({h.serial})" for h in handles}
    rank_in = {h.serial: idx for idx, h in enumerate(handles)}
    try:
        for h in handles:
            h.configure_for_chain_probe()
        time.sleep(0.065)
        counts = {h.serial: h.proc_count() for h in handles}
        max_cycle_s = max(
            max(
                float(h.config.effective_exposure_ms) / 1000.0,
                (1.0 / float(h.config.estimated_fps)) if (h.config.estimated_fps and h.config.estimated_fps > 0) else 0.045,
            )
            for h in handles
        )
        wait_s = max(0.065, max_cycle_s + 0.030)
        reach: dict[str, set[str]] = {}

        for h in handles:
            h.force_trigger()
            time.sleep(wait_s)
            after = {x.serial: x.proc_count() for x in handles}
            deltas = {ser: after[ser] - counts[ser] for ser in counts}
            counts = after
            if any(d > 1 for d in deltas.values()):
                raise RuntimeError("SMA ring loop detected; disconnect tail SMA #4 output")
            fired = {ser for ser, d in deltas.items() if d >= 1}
            fired.add(h.serial)
            reach[h.serial] = fired
    finally:
        for h in handles:
            try:
                h.stop_stream()
            except Exception:
                pass

    has_parent: set[str] = set()
    for u, rset in reach.items():
        for v in rset:
            if v != u:
                has_parent.add(v)

    roots = [h.serial for h in handles if h.serial not in has_parent]
    roots.sort(key=lambda u: (-len(reach.get(u, ())), rank_in[u]))

    visited: set[str] = set()
    groups: list[list[str]] = []
    for root in roots:
        if root in visited:
            continue
        members = [ser for ser in reach.get(root, {root}) if ser not in visited]
        # Order so every upstream sender precedes its downstream receivers while keeping stable tie-breaking
        members.sort(key=lambda ser: (0 if ser == root else 1, -len(reach.get(ser, ())), rank_in[ser]))
        if members:
            visited.update(members)
            groups.append(members)

    for h in handles:
        if h.serial not in visited:
            visited.add(h.serial)
            groups.append([h.serial])

    groups.sort(key=lambda g: (-len(g), rank_in[g[0]]))
    ordered = [ser for g in groups for ser in g]

    def _describe_group(group: list[str]) -> tuple[str, str]:
        if len(group) == 1:
            return "single", names[group[0]]
        sizes = [len(reach.get(s, ())) for s in group]
        if sizes == list(range(len(group), 0, -1)):
            return "chain", " ──► ".join(names[s] for s in group)
        if len(group) >= 3 and all(len(reach.get(s, ())) == 1 for s in group[1:]):
            children = ", ".join(names[s] for s in group[1:])
            return "star", f"{names[group[0]]} ──► [{children}]"
        children = ", ".join(names[s] for s in group[1:])
        return "tree", f"{names[group[0]]} ──► {{{children}}}"

    if len(groups) == 1:
        kind, desc = _describe_group(groups[0])
        if kind == "star":
            msg = f"Star broadcast detected ({len(ordered)} cameras): {desc}"
        elif kind == "tree":
            msg = f"Trigger tree detected ({len(ordered)} cameras): {desc}"
        else:
            msg = f"Chain detected ({len(ordered)} cameras): {desc}"
    else:
        parts = [_describe_group(g)[1] for g in groups]
        msg = f"Disconnected segments ({len(groups)}): {'  |  '.join(parts)}"
    return ordered, groups, msg


def detect_pico_gp_slots(
    handles,
    port: str,
    *,
    pulse_us: int = 100,
    channels: tuple[int, ...] = (1, 2, 3, 4, 5),
    pico_factory=Pico,
) -> tuple[dict[str, int], str]:
    """
    Probe physical Pico GP1-GP5 -> camera SMA #1 wiring by emitting one single pulse per GP channel.
    Returns ({serial: gp_slot}, status_message). Unresponsive cameras map to slot 0.
    """
    if not handles:
        return {}, "No cameras online"
    if not (port or "").strip():
        raise ValueError("Select a Pico serial port before probing GP1–GP5")

    pulse = max(20, int(pulse_us))
    probe_period = max(5000, pulse + 2000)
    pico = pico_factory(port.strip())
    slot_map: dict[str, int] = {h.serial: 0 for h in handles}
    armed = []
    try:
        for h in handles:
            try:
                h.configure_for_chain_probe(expos_out=False)
                armed.append(h)
            except Exception as exc:
                DIAG.warn("pico", f"GP probe skipped unresponsive camera {h.config.view_name} ({h.serial}): {exc}")
        if not armed:
            return slot_map, "No cameras ready for GP probe"
        time.sleep(0.065)
        counts: dict[str, int] = {}
        live_armed = []
        for h in armed:
            try:
                counts[h.serial] = h.proc_count()
                live_armed.append(h)
            except Exception:
                pass
        armed = live_armed
        if not armed:
            return slot_map, "No cameras ready for GP probe"
        max_cycle_s = max(
            max(
                float(h.config.effective_exposure_ms) / 1000.0,
                (1.0 / float(h.config.estimated_fps)) if (h.config.estimated_fps and h.config.estimated_fps > 0) else 0.045,
            )
            for h in armed
        )
        wait_s = max(0.065, max_cycle_s + 0.030)

        for slot in channels:
            if slot not in range(1, 6):
                continue
            pico.start(probe_period, pulse, 1, [slot], marker_us=0)
            time.sleep(wait_s)
            pico.ensure_idle(timeout=0.5)
            for h in list(armed):
                try:
                    cnt = h.proc_count()
                except Exception:
                    armed.remove(h)
                    continue
                if cnt - counts[h.serial] >= 1 and slot_map[h.serial] == 0:
                    slot_map[h.serial] = int(slot)
                counts[h.serial] = cnt
    finally:
        try:
            pico.close()
        except Exception:
            pass
        for h in armed:
            try:
                h.stop_stream()
            except Exception:
                pass

    detected = [(slot, h.serial) for h in handles if (slot := slot_map[h.serial]) in range(1, 6)]
    detected.sort(key=lambda pair: (pair[0], pair[1]))
    missing = [h.serial for h in handles if slot_map[h.serial] == 0]
    parts = [f"GP{slot}→{ser}" for slot, ser in detected]
    if not missing:
        msg = f"Pico GP detected ({len(detected)}/{len(handles)}): {', '.join(parts)}"
    elif detected:
        msg = f"Pico GP detected ({len(detected)}/{len(handles)}): {', '.join(parts)} · Missing: {', '.join(missing)}"
    else:
        msg = f"No cameras responded to GP1–GP5 on {port.strip()}"
    return slot_map, msg


def stop_handles_safely(handles) -> None:
    """Stop acquisition streams sequentially with per-camera isolation (PCO_Recorder.dll is not thread-safe)."""
    for h in list(handles or ()):
        h.next_beat_ns = 0
        try:
            h.stop_stream()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Unified Sync Controllers for the 4 Modes
# ---------------------------------------------------------------------------


class IndependentSyncController:
    mode = "independent"

    def __init__(self):
        self._running = False

    def prepare(self, handles, preview: bool) -> None:
        for h in handles:
            h.prepare_for_session("independent", preview=preview, sync_clock=not preview)

    def start_streams(self, handles, preview: bool) -> None:
        for h in handles:
            h.start_stream(preview)

    def start_clock(self, target_pulses: int = 0) -> None:
        self._running = True

    def update_rate(self, fps: int, pulse_us: int | None = None, channels=None) -> None:
        pass

    def status(self) -> tuple[bool, int, dict[str, int]]:
        return (not self._running), 0, {}

    def assign_trigger_id(self, view_name: str, seq_index: int, frame) -> int:
        return -1

    def stop_clock(self) -> int:
        self._running = False
        return 0

    def stop_streams(self, handles) -> None:
        stop_handles_safely(handles)

    def close(self) -> None:
        self._running = False


class SoftwareSyncController:
    """Precision workstation software trigger using concurrent lock-step threads."""

    mode = "software"

    def __init__(self, fps: int):
        self.fps = clamp_fps(fps)
        self.period_us = period_from_fps(self.fps)
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._stop = Event()
        self._handles = []
        self._workers: list[Thread] = []
        self._master: Thread | None = None
        self._beat_id = 0
        self._beat_ns = 0
        self._pulses_sent = 0
        self._idle = True
        self._accepted: dict[str, deque[int]] = {}
        self._missed: dict[str, int] = {}
        self._retried: dict[str, int] = {}

    def prepare(self, handles, preview: bool) -> None:
        self._handles = list(handles)
        self._accepted = {h.config.view_name: deque() for h in handles}
        self._missed = {h.config.view_name: 0 for h in handles}
        self._retried = {h.config.view_name: 0 for h in handles}
        shared_exp_s = compute_shared_auto_exposure_s([h.config for h in handles], "software", self.fps)
        for h in handles:
            h.prepare_for_session(
                "software",
                preview=preview,
                global_fps=self.fps,
                sync_clock=not preview,
                shared_auto_exp_s=shared_exp_s,
            )

    def start_streams(self, handles, preview: bool) -> None:
        for h in handles:
            h.start_stream(preview)

    def _camera_worker(self, handle) -> None:
        _elevate_thread_priority()
        name = handle.config.view_name
        seen = 0
        while True:
            with self._cond:
                while self._beat_id == seen and not self._stop.is_set():
                    self._cond.wait()
                if self._stop.is_set() and self._beat_id == seen:
                    return
                pulse_id = self._beat_id
                beat_ns = self._beat_ns
                period_us = self.period_us
                seen = pulse_id
            # Allow up to 2.8 ms retry window when running <= 26 Hz (>= 38 ms period)
            win_ns = 2_800_000 if period_us >= 38_000 else 1_500_000
            ok, retries = _force_trigger_with_retry(handle, self._stop, beat_ns, max_window_ns=win_ns)
            with self._lock:
                if ok:
                    self._accepted[name].append(pulse_id)
                    if retries:
                        self._retried[name] = self._retried.get(name, 0) + 1
                else:
                    self._missed[name] = self._missed.get(name, 0) + 1
            if not ok:
                DIAG.anomaly(f"miss_{name}", "sync", f"{name} missed software pulse #{pulse_id}", retries=retries)
            elif retries:
                DIAG.anomaly(f"retry_{name}", "sync", f"{name} trigger succeeded on retry #{retries} at pulse #{pulse_id}")

    def _clock_loop(self, target_pulses: int) -> None:
        _elevate_thread_priority()
        with _WinTimerResolution():
            phase_origin_ns = time.perf_counter_ns() + 2_000_000
            phase_step = 0
            with self._lock:
                phase_fps = self.fps
            next_ns = phase_origin_ns
            for h in self._handles:
                h.next_beat_ns = next_ns
            while not self._stop.is_set():
                if not _sleep_until_ns(next_ns, self._stop):
                    break
                fired_ns = time.perf_counter_ns()
                with self._cond:
                    self._beat_id += 1
                    self._beat_ns = fired_ns
                    self._pulses_sent = self._beat_id
                    pulse_num = self._pulses_sent
                    cur_fps = self.fps
                    self._cond.notify_all()
                if target_pulses > 0 and pulse_num >= target_pulses:
                    break
                if cur_fps != phase_fps:
                    phase_fps = cur_fps
                    phase_origin_ns = fired_ns
                    phase_step = 0
                phase_step += 1
                ideal_period_ns = round(1_000_000_000 / phase_fps)
                safe_gap_ns = _min_safe_gap_ns(self._handles, ideal_period_ns)
                next_ns = phase_origin_ns + round(phase_step * 1_000_000_000 / phase_fps)
                if next_ns < fired_ns + safe_gap_ns:
                    next_ns = fired_ns + safe_gap_ns
                    phase_origin_ns = next_ns
                    phase_step = 0
                now_ns = time.perf_counter_ns()
                if now_ns > next_ns + ideal_period_ns:
                    next_ns = now_ns + ideal_period_ns
                    phase_origin_ns = next_ns
                    phase_step = 0
                for h in self._handles:
                    h.next_beat_ns = next_ns
        for h in self._handles:
            h.next_beat_ns = 0
        with self._cond:
            self._idle = True
            self._stop.set()
            self._cond.notify_all()

    def start_clock(self, target_pulses: int = 0) -> None:
        self._stop.clear()
        self._idle = False
        self._workers = [Thread(target=self._camera_worker, args=(h,), daemon=True) for h in self._handles]
        for w in self._workers:
            w.start()
        self._master = Thread(target=self._clock_loop, args=(target_pulses,), daemon=True)
        self._master.start()

    def update_rate(self, fps: int, pulse_us: int | None = None, channels=None) -> None:
        hz = clamp_fps(fps)
        new_period = period_from_fps(hz)
        with self._lock:
            self.fps = hz
            self.period_us = new_period

    def status(self) -> tuple[bool, int, dict[str, int]]:
        with self._lock:
            return self._idle, self._pulses_sent, dict(self._missed)

    def assign_trigger_id(self, view_name: str, seq_index: int, frame) -> int:
        with self._lock:
            q = self._accepted.get(view_name)
            if q:
                return q.popleft()
            return seq_index + 1

    def stop_clock(self) -> int:
        with self._cond:
            self._stop.set()
            self._cond.notify_all()
        if self._master and self._master.is_alive():
            self._master.join(timeout=2.0)
        for w in self._workers:
            if w.is_alive():
                w.join(timeout=1.0)
        with self._lock:
            self._idle = True
            return self._pulses_sent

    def stop_streams(self, handles) -> None:
        stop_handles_safely(handles)

    def close(self) -> None:
        self.stop_clock()


class DaisyChainSyncController:
    """
    Hardware FPGA master-slave daisy-chain controller (Scheme B):
    Head (#1) runs in internal `auto sequence` crystal-timed mode and drives downstream cameras
    via SMA #4 (Status Expos) -> SMA #1 (Exp Trig In); USB only starts and stops acquisition.
    """

    mode = "daisy_chain"

    def __init__(self, fps: int):
        self.fps = clamp_fps(fps)
        self.period_us = period_from_fps(self.fps)
        self._lock = Lock()
        self._handles = []
        self._preview = False
        self._head_name = ""
        self._head_fid0: int | None = None
        self._head_pulses = 0
        self._pulses_sent = 0
        self._target_pulses = 0
        self._idle = True
        self._stopping_head = False
        self._head_drained = False
        self._last_hw_ns: dict[str, int] = {}
        self._last_assigned: dict[str, int] = {}

    def prepare(self, handles, preview: bool) -> None:
        self._handles = list(handles)
        self._preview = bool(preview)
        self._head_name = self._handles[0].config.view_name if self._handles else ""
        self._head_fid0 = None
        self._head_pulses = 0
        self._pulses_sent = 0
        self._stopping_head = False
        self._head_drained = False
        self._last_hw_ns.clear()
        self._last_assigned.clear()
        n = len(self._handles)
        shared_exp_s = compute_shared_auto_exposure_s([h.config for h in self._handles], "daisy_chain", self.fps)
        for idx, h in enumerate(self._handles):
            h.prepare_for_session(
                "daisy_chain",
                preview=preview,
                global_fps=self.fps,
                is_chain_head=(idx == 0),
                is_chain_sender=(idx < n - 1),
                sync_clock=not preview,
                shared_auto_exp_s=shared_exp_s,
            )

    def start_streams(self, handles, preview: bool) -> None:
        # Arm downstream SMA slaves first so every slave is waiting on SMA #1 before Master starts
        for h in reversed(handles[1:]):
            h.start_stream(preview)

    def start_clock(self, target_pulses: int = 0) -> None:
        with self._lock:
            self._target_pulses = max(0, int(target_pulses))
            self._stopping_head = False
            self._head_drained = False
            self._idle = False
        if self._handles:
            self._handles[0].start_stream(self._preview)

    def _halt_head_once(self) -> None:
        head = self._handles[0] if self._handles else None
        do_halt = False
        with self._lock:
            if not self._stopping_head:
                self._stopping_head = True
                self._idle = True
                do_halt = True
        if do_halt and head is not None:
            head.halt_acquisition()

    def _refresh_head_drain_state(self) -> None:
        if not self._stopping_head or self._head_drained or not self._handles:
            return
        head = self._handles[0]
        try:
            st = head.device.rec.get_status()
            fifo_left = int(st["dwProcImgCount"]) if getattr(head, "_fifo_stream", False) else 0
            if not st["bIsRunning"] and fifo_left == 0:
                with self._lock:
                    self._head_drained = True
        except Exception:
            pass

    def update_rate(self, fps: int, pulse_us: int | None = None, channels=None) -> None:
        hz = clamp_fps(fps)
        new_period = period_from_fps(hz)
        with self._lock:
            self.fps = hz
            self.period_us = new_period

    def status(self) -> tuple[bool, int, dict[str, int]]:
        self._refresh_head_drain_state()
        with self._lock:
            return self._idle, self._pulses_sent, {}

    def assign_trigger_id(self, view_name: str, seq_index: int, frame) -> int:
        self._refresh_head_drain_state()
        halt_needed = False
        with self._lock:
            prev_id = self._last_assigned.get(view_name, 0)
            prev_hw = self._last_hw_ns.get(view_name, -1)
            ideal_period_us = 1_000_000.0 / max(1, self.fps)

            if view_name == self._head_name:
                if self._head_fid0 is None:
                    self._head_fid0 = frame.camera_frame_id if frame.camera_frame_id > 0 else 1
                if not self._preview and frame.camera_frame_id >= self._head_fid0:
                    assigned = int(frame.camera_frame_id - self._head_fid0 + 1)
                else:
                    assigned = seq_index + 1
                assigned = max(prev_id + 1, assigned)
                if self._target_pulses > 0 and assigned > self._target_pulses:
                    halt_needed = True
                    assigned = 0
                else:
                    self._head_pulses = max(self._head_pulses, assigned)
                    self._pulses_sent = max(self._pulses_sent, self._head_pulses)
                    if self._target_pulses > 0 and self._head_pulses >= self._target_pulses:
                        halt_needed = True
            else:
                hop = 1
                if prev_hw > 0 and frame.hardware_time_ns > prev_hw:
                    dt_us = (frame.hardware_time_ns - prev_hw) / 1000.0
                    hop = max(1, round(dt_us / ideal_period_us))
                assigned = prev_id + hop
                if self._target_pulses > 0 and assigned > self._target_pulses:
                    assigned = 0
                elif self._stopping_head and self._head_drained and self._head_pulses > 0 and assigned > self._head_pulses:
                    # Trim trailing slave frame triggered at the exact microsecond Master halted
                    assigned = 0
                elif not self._stopping_head:
                    self._pulses_sent = max(self._pulses_sent, assigned)

            if assigned > 0:
                self._last_assigned[view_name] = assigned
                if frame.hardware_time_ns > 0:
                    self._last_hw_ns[view_name] = frame.hardware_time_ns

        if halt_needed:
            self._halt_head_once()
        return assigned

    def stop_clock(self) -> int:
        self._halt_head_once()
        self._refresh_head_drain_state()
        with self._lock:
            return self._head_pulses or self._pulses_sent

    def stop_streams(self, handles) -> None:
        stop_handles_safely(handles)

    def close(self) -> None:
        self.stop_clock()


class PicoSyncController:
    """External Pico H PIO GPIO hardware synchronizer (GP1–GP5 cameras + GP6 EEG/EMG marker)."""

    mode = "pico"

    def __init__(
        self,
        port: str,
        fps: int,
        pulse_us: int = 100,
        extra_channels=(),
        *,
        marker_enabled: bool = True,
        marker_pulse_us: int = DEFAULT_MARKER_US,
        pico_factory=Pico,
    ):
        if not port:
            raise ValueError("Select a Pico serial port in Sync")
        self.port_name = port
        self.fps = clamp_fps(fps)
        self.period_us = period_from_fps(self.fps)
        self.pulse_us = int(pulse_us)
        self.extra_channels = [int(c) for c in extra_channels if int(c) in range(1, 6)]
        self.marker_enabled = bool(marker_enabled)
        self.marker_pulse_us = validate_marker_pulse(marker_pulse_us) if self.marker_enabled else 0
        self.active_slots: list[int] = []
        self._camera_slots: dict[str, int] = {}
        self._preview = True
        self._pico_factory = pico_factory
        self._pico: Pico | None = None
        self._lock = Lock()
        self._last_hw_ns: dict[str, int] = {}
        self._last_assigned: dict[str, int] = {}
        self._started = False
        self._stopped = False
        self._telemetry: dict = {}

    def prepare(self, handles, preview: bool) -> None:
        self._preview = bool(preview)
        self._started = False
        self._stopped = False
        self._last_hw_ns.clear()
        self._last_assigned.clear()
        cam_slots = [h.config.gpio_slot for h in handles]
        if any(s not in range(1, 6) for s in cam_slots) or len(set(cam_slots)) != len(cam_slots):
            raise ValueError("Assign a unique GPIO slot (GP1–GP5) to each active camera")
        self._camera_slots = {h.config.view_name: int(h.config.gpio_slot) for h in handles}
        self.active_slots = sorted(set(cam_slots) | set(self.extra_channels))
        validate_pico_trigger(self.period_us, self.pulse_us, self.active_slots)
        self._pico = self._pico_factory(self.port_name)
        self._pico.ensure_idle()
        active_marker_us = (
            self.marker_pulse_us
            if (not self._preview and self.marker_enabled and self._pico.supports_marker)
            else 0
        )
        self._telemetry = {
            "port": self.port_name,
            "firmware": getattr(self._pico, "firmware", ""),
            "camera_slots": dict(self._camera_slots),
            "active_slots": list(self.active_slots),
            "period_us": self.period_us,
            "pulse_us": self.pulse_us,
            "marker_pin": "GP6",
            "marker_enabled": bool(not self._preview and self.marker_enabled),
            "marker_pulse_us": active_marker_us,
            "markers_emitted": 0,
            "start_host_monotonic_ns": 0,
            "end_host_monotonic_ns": 0,
            "hardware_span_us": 0,
        }
        DIAG.info(
            "pico",
            f"Prepared External trigger ({'Live' if self._preview else 'Record'} @ {self.fps} Hz)",
            port=self.port_name,
            firmware=self._telemetry["firmware"],
            camera_slots=self._camera_slots,
            active_slots=[f"GP{s}" for s in self.active_slots],
            period_us=self.period_us,
            pulse_us=self.pulse_us,
            gp6_marker_us=active_marker_us,
        )
        shared_exp_s = compute_shared_auto_exposure_s([h.config for h in handles], "pico", self.fps)
        for h in handles:
            h.prepare_for_session(
                "pico",
                preview=preview,
                global_fps=self.fps,
                sync_clock=not preview,
                shared_auto_exp_s=shared_exp_s,
            )

    def start_streams(self, handles, preview: bool) -> None:
        for h in handles:
            h.start_stream(preview)

    def start_clock(self, target_pulses: int = 0) -> None:
        with self._lock:
            if self._pico is not None:
                marker_us = self.marker_pulse_us if (not self._preview and self.marker_enabled) else 0
                self._pico.start(
                    self.period_us,
                    self.pulse_us,
                    int(target_pulses),
                    self.active_slots,
                    marker_us=marker_us,
                )
                self._started = True
                start_ns = time.monotonic_ns()
                self._telemetry["start_host_monotonic_ns"] = start_ns
                self._telemetry["target_pulses"] = int(target_pulses)
                hw_dbg = {}
                try:
                    hw_dbg = self._pico.debug_info()
                    self._telemetry["markers_emitted"] = int(hw_dbg.get("markers", 1 if marker_us > 0 else 0))
                except Exception as exc:
                    DIAG.debug("pico", f"Post-start DEBUG query failed: {exc}")
                DIAG.info(
                    "pico",
                    f"Trigger clock started (GP{','.join(str(s) for s in self.active_slots)}"
                    + (f" + GP6 start/end marker {marker_us} us)" if marker_us > 0 else ")"),
                    target_pulses=int(target_pulses),
                    period_us=self.period_us,
                    pulse_us=self.pulse_us,
                    marker_us=marker_us,
                    hw=hw_dbg or None,
                )

    def update_rate(self, fps: int, pulse_us: int | None = None, channels=None) -> None:
        with self._lock:
            new_fps = clamp_fps(fps)
            new_period = period_from_fps(new_fps)
            new_high = self.pulse_us if pulse_us is None else int(pulse_us)
            new_slots = self.active_slots if channels is None else sorted(set(channels))
            validate_pico_trigger(new_period, new_high, new_slots)
            if self._pico is not None:
                self._pico.update(new_period, new_high, new_slots)
            self.fps, self.period_us, self.pulse_us, self.active_slots = new_fps, new_period, new_high, new_slots
            self._telemetry["period_us"] = new_period
            self._telemetry["pulse_us"] = new_high
            self._telemetry["active_slots"] = list(new_slots)
            DIAG.info(
                "pico",
                f"Updated Pico rate to {new_fps} Hz",
                period_us=new_period,
                pulse_us=new_high,
                active_slots=[f"GP{s}" for s in new_slots],
            )

    def status(self) -> tuple[bool, int, dict[str, int]]:
        with self._lock:
            if self._pico is None or not self._started:
                return True, 0, {}
            idle, sent = self._pico.status()
            return idle, sent, {}

    def assign_trigger_id(self, view_name: str, seq_index: int, frame) -> int:
        with self._lock:
            prev_id = self._last_assigned.get(view_name, 0)
            prev_hw = self._last_hw_ns.get(view_name, -1)
            hop = 1
            dt_us = 0.0
            if prev_hw > 0 and frame.hardware_time_ns > prev_hw:
                dt_us = (frame.hardware_time_ns - prev_hw) / 1000.0
                hop = max(1, round(dt_us / max(1, self.period_us)))
            assigned = prev_id + hop
            self._last_assigned[view_name] = assigned
            if frame.hardware_time_ns > 0:
                self._last_hw_ns[view_name] = frame.hardware_time_ns
            if hop > 1:
                DIAG.anomaly(
                    f"pico_skip_{view_name}",
                    "pico",
                    f"{view_name} skipped {hop - 1} Pico pulse(s) at trigger_id={assigned}",
                    view=view_name,
                    gpio=f"GP{self._camera_slots.get(view_name, 0)}",
                    prev_id=prev_id,
                    assigned=assigned,
                    dt_us=round(dt_us, 1),
                    period_us=self.period_us,
                )
            return assigned

    def telemetry(self) -> dict:
        with self._lock:
            return dict(self._telemetry)

    def stop_clock(self) -> int:
        with self._lock:
            if self._pico is None or not self._started:
                return 0
            if self._stopped:
                return int(self._telemetry.get("sent", 0))
            sent = self._pico.ensure_idle(timeout=2.0)
            self._stopped = True
            self._telemetry["sent"] = sent
            self._telemetry["end_host_monotonic_ns"] = time.monotonic_ns()
            hw_dbg = {}
            try:
                hw_dbg = self._pico.debug_info()
                if "markers" in hw_dbg:
                    self._telemetry["markers_emitted"] = int(hw_dbg["markers"])
                if "span_us" in hw_dbg:
                    self._telemetry["hardware_span_us"] = int(hw_dbg["span_us"])
                self._telemetry["hardware_debug"] = hw_dbg
            except Exception as exc:
                DIAG.debug("pico", f"Post-stop DEBUG query failed: {exc}")
            DIAG.info(
                "pico",
                f"Trigger clock stopped (sent={sent}, gp6_markers={self._telemetry.get('markers_emitted', 0)})",
                sent=sent,
                markers=self._telemetry.get("markers_emitted", 0),
                span_ms=round(self._telemetry.get("hardware_span_us", 0) / 1000.0, 3),
                hw=hw_dbg or None,
            )
            return sent

    def stop_streams(self, handles) -> None:
        stop_handles_safely(handles)

    def close(self) -> None:
        with self._lock:
            if self._pico is not None:
                try:
                    if not self._stopped:
                        self._pico.ensure_idle(timeout=1.0)
                except Exception:
                    pass
                self._pico.close()
                self._pico = None


def create_sync_controller(sync_settings, *, pico_factory=Pico):
    mode = sync_settings.mode
    if mode == "independent":
        return IndependentSyncController()
    if mode == "software":
        return SoftwareSyncController(sync_settings.fps)
    if mode == "daisy_chain":
        return DaisyChainSyncController(sync_settings.fps)
    if mode == "pico":
        return PicoSyncController(
            sync_settings.pico_port,
            sync_settings.fps,
            sync_settings.pulse_us,
            sync_settings.pico_channels,
            marker_enabled=getattr(sync_settings, "marker_enabled", True),
            marker_pulse_us=getattr(sync_settings, "marker_pulse_us", DEFAULT_MARKER_US),
            pico_factory=pico_factory,
        )
    raise ValueError(f"Unknown sync mode: {mode}")
