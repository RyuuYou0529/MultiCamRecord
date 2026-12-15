from collections import deque
import json
from pathlib import Path
import tempfile
from threading import Event, Lock, Thread
import time
import unittest
import zipfile

import numpy as np

from multicam_record.analyze import analyze_session
from multicam_record.camera import CameraPool, PcoCameraHandle
from multicam_record.diagnostics import DIAG
from multicam_record.engine import AcquisitionEngine
from multicam_record.schema import RecordingSettings, SyncSettings
from multicam_record.sync import (
    Pico,
    detect_daisy_chain,
    detect_pico_gp_slots,
    period_from_fps,
    stop_handles_safely,
    validate_pico_trigger,
)


class _MockSdk:
    def __init__(self, dev):
        self.dev = dev
        self._delay = (0, "us")
        self._expos = (2000, "us")
        self._armed_delay_s = 0.0
        self._armed_expos_s = 0.002

    def set_timeouts(self, **kwargs):
        pass

    def get_recording_state(self):
        return {"recording state": "on" if self.dev.running else "off"}

    def set_recording_state(self, state):
        self.dev.running = state == "on"

    def get_camera_setup(self, key):
        return {"setup": "rolling shutter"}

    def get_delay_exposure_time(self):
        return {
            "delay": self._delay[0],
            "delay timebase": self._delay[1],
            "exposure": self._expos[0],
            "exposure timebase": self._expos[1],
        }

    def set_delay_exposure_time(self, delay, delay_tb, exposure, exposure_tb):
        scale_ns = {"ns": 1, "us": 1_000, "ms": 1_000_000}
        if delay_tb == "ns":
            raise ValueError("0xa00a3001: delay_timebase 'ns' unsupported")
        step_exp_ns = int(round(self.dev.description.get("min exposure step", 1e-7) * 1e9))
        if exposure_tb == "ns" and step_exp_ns >= 1000:
            raise ValueError("0xa00a3001: exposure_timebase 'ns' unsupported for >=1us step")
        exp_ns = int(exposure) * scale_ns[exposure_tb]
        min_exp_ns = int(round(self.dev.description["min exposure time"] * 1e9))
        if exp_ns < min_exp_ns:
            raise ValueError(f"0xa00a3001: exposure {exp_ns}ns < min {min_exp_ns}ns")
        self._delay = (int(delay), str(delay_tb))
        self._expos = (int(exposure), str(exposure_tb))
        self.dev.conf["delay time"] = int(delay) * scale_ns[delay_tb] * 1e-9
        self.dev.conf["exposure time"] = exp_ns * 1e-9

    def arm_camera(self):
        self._armed_delay_s = float(self.dev.conf["delay time"])
        self._armed_expos_s = float(self.dev.conf["exposure time"])

    def get_coc_runtime(self):
        readout_s = 0.031396 if self.dev.is_55 else 0.020
        return {"coc runtime": self._armed_delay_s + max(readout_s, self._armed_expos_s)}

    def set_binning(self, bx, by, mode):
        self.dev.conf["binning"] = (bx, by, mode)

    def set_bit_alignment(self, mode):
        pass

    def set_date_time(self, *args):
        pass

    def get_error_text(self, code):
        return f"err {code:#x}"

    def force_trigger(self):
        return {"triggered": "successful" if self.dev.fire() else "unsuccessful"}


class _MockRec:
    def __init__(self, dev):
        self.dev = dev

    def get_status(self):
        with self.dev.lock:
            n = len(self.dev.fifo) if self.dev.mode == "fifo" else self.dev.count
            return {"dwLastError": 0, "bFIFOOverflow": False, "dwProcImgCount": n, "bIsRunning": self.dev.running}


class _MockCamera:
    def __init__(self, serial: str, model: str = "pco.edge 4.2m LT"):
        self.camera_serial = int(serial)
        self.camera_name = model
        self.is_55 = "5.5" in model
        max_w, max_h = (2560, 2160) if self.is_55 else (2048, 2048)
        self.description = {
            "max width": max_w,
            "max height": max_h,
            "min width": 64,
            "min height": 16,
            "roi steps": (4, 1),
            "roi is horz symmetric": False,
            "roi is vert symmetric": True,
            "binning horz vec": [1, 2, 4],
            "binning vert vec": [1, 2, 4],
            "has average binning": False,
            "min exposure time": 0.000488 if self.is_55 else 0.0001,
            "max exposure time": 5.0,
            "min delay time": 0.0,
            "max delay time": 5.0,
            "pixelrates": [86_000_000] if self.is_55 else [110_000_000],
            "bit resolution": 16,
            "has acquire": True,
            "has metadata": True,
            "has timestamp": True,
        }
        self.conf = {
            "roi": (1, 1, max_w, max_h),
            "exposure time": 0.002,
            "delay time": 0.0,
            "pixel rate": self.description["pixelrates"][0],
            "conversion factor": 0.46,
            "trigger": "auto sequence",
            "acquire": "auto",
            "metadata": "on",
            "noise filter": "on",
            "binning": (1, 1, "sum"),
        }
        self.hwio1_on = False
        self.hwio4_on = False
        self.downstream = None
        self.running = False
        self.mode = "ring buffer"
        self.count = 0
        self.fifo = deque()
        self.last_frame = None
        self.lock = Lock()
        self._auto_stop = Event()
        self._auto_thread = None
        self._sim_hw_ns = 1_700_000_000_000_000_000
        self.sdk = _MockSdk(self)
        self.rec = _MockRec(self)

    @property
    def configuration(self):
        return dict(self.conf)

    @configuration.setter
    def configuration(self, patch):
        self.conf.update(patch)
        self.sdk.arm_camera()

    def configureHWIO_1_exposureTrigger(self, on: bool, polarity: str):
        self.hwio1_on = bool(on)

    def configureHWIO_4_statusExpos(self, on: bool, polarity: str, signal_type: str, signal_timing=None):
        self.hwio4_on = bool(on)

    def fire(self, depth: int = 0, hw_ns: int | None = None) -> bool:
        if not self.running or depth > 8:
            return False
        x0, y0, x1, y1 = self.conf["roi"]
        h, w = y1 - y0 + 1, x1 - x0 + 1
        stamp_ns = (hw_ns + depth * 8_000) if hw_ns is not None else time.time_ns()
        sec, sub_s = stamp_ns // 10**9, (stamp_ns % 10**9) / 1e9
        tm = time.gmtime(sec)
        with self.lock:
            self.count += 1
            arr = np.full((h, w), self.count * 100, dtype=np.uint16)
            meta = {
                "timestamp": {
                    "year": tm.tm_year,
                    "month": tm.tm_mon,
                    "day": tm.tm_mday,
                    "hour": tm.tm_hour,
                    "minute": tm.tm_min,
                    "second": tm.tm_sec + sub_s,
                    "image counter": self.count,
                }
            }
            self.last_frame = (arr, meta)
            if self.mode == "fifo":
                self.fifo.append((arr, meta))
        if self.hwio4_on and self.downstream is not None:
            targets = self.downstream if isinstance(self.downstream, (list, tuple)) else [self.downstream]
            for child in targets:
                if child.running and child.hwio1_on:
                    child.fire(depth + 1, hw_ns=hw_ns)
        return True

    def _auto_loop(self):
        period_s = max(0.010, float(self.sdk.get_coc_runtime()["coc runtime"]))
        next_ns = time.perf_counter_ns() + 1_000_000
        step_ns = round(period_s * 1e9)
        sim_ns = self._sim_hw_ns
        while not self._auto_stop.is_set() and self.running:
            rem_s = (next_ns - time.perf_counter_ns()) / 1e9
            if rem_s > 0 and self._auto_stop.wait(rem_s):
                break
            if not self.running:
                break
            sim_ns += step_ns
            self.fire(0, hw_ns=sim_ns)
            next_ns += step_ns

    def record(self, number_of_images=4, mode="ring buffer"):
        self.stop()
        with self.lock:
            self.count = 0
            self.fifo.clear()
            self.last_frame = None
            self.mode = mode
            self.running = True
        if self.conf.get("trigger") == "auto sequence":
            self._auto_stop.clear()
            self._auto_thread = Thread(target=self._auto_loop, daemon=True)
            self._auto_thread.start()

    def image(self, idx, data_format="Mono16"):
        with self.lock:
            if idx == 0xFFFFFFFF or self.mode != "fifo":
                return self.last_frame
            return self.fifo.popleft()

    def stop(self):
        self.running = False
        self._auto_stop.set()
        if self._auto_thread and self._auto_thread.is_alive():
            self._auto_thread.join(timeout=1.0)

    def close(self):
        self.running = False


class EngineAndSyncTests(unittest.TestCase):
    def test_sync_primitives_and_daisy_chain_probe(self):
        self.assertEqual(period_from_fps(25), 40_000)
        self.assertEqual(validate_pico_trigger(40_000, 100, [1, 3]), 0b101)

        d1, d2 = _MockCamera("1001"), _MockCamera("1002")
        d1.downstream = d2
        h1, h2 = PcoCameraHandle(d1), PcoCameraHandle(d2)
        h1.apply_initial_preset(fps=30)
        h2.apply_initial_preset(fps=30)
        h1.config.view_name, h2.config.view_name = "cam1", "cam2"

        ordered, chains, _ = detect_daisy_chain([h2, h1])
        self.assertEqual(ordered, ["1001", "1002"])
        self.assertEqual(len(chains), 1)

        # 1-to-N star broadcast (4.2m LT SMA #4 -> 1-to-5 splitter -> three 5.5m SMA #1)
        s_master = _MockCamera("61006017", "pco.edge 4.2m LT")
        s_cam1 = _MockCamera("61000888", "pco.edge 5.5m USB")
        s_cam2 = _MockCamera("61002364", "pco.edge 5.5m USB")
        s_cam4 = _MockCamera("61007943", "pco.edge 5.5m USB")
        s_master.downstream = [s_cam1, s_cam2, s_cam4]
        star_handles = [PcoCameraHandle(d) for d in (s_cam1, s_master, s_cam2, s_cam4)]
        for idx, h in enumerate(star_handles, start=1):
            h.apply_initial_preset(fps=30)
            h.config.view_name = f"v{idx}"
        star_order, star_groups, star_msg = detect_daisy_chain(star_handles)
        self.assertEqual(star_order[0], "61006017")
        self.assertEqual(set(star_order[1:]), {"61000888", "61002364", "61007943"})
        self.assertEqual(len(star_groups), 1)
        self.assertIn("Star broadcast detected", star_msg)

        # Disconnected camera in a star rig must be reported as a separate segment while keeping Master #1
        s_master.downstream = [s_cam1, s_cam2]
        disc_order, disc_groups, disc_msg = detect_daisy_chain(star_handles)
        self.assertEqual(disc_order[0], "61006017")
        self.assertEqual(len(disc_groups), 2)
        self.assertEqual(disc_groups[1], ["61007943"])
        self.assertIn("Disconnected segments", disc_msg)

        # Mixed 4.2m + 5.5m rig-wide Auto Exposure must unify both cameras to the exact same duration
        # and stay 100% idempotent across repeated apply_configs calls (including Master delay & float edge cases)
        m42 = _MockCamera("6017", "pco.edge 4.2m LT")
        m55 = _MockCamera("2364", "pco.edge 5.5m USB")
        m55.description["min exposure time"] = 488283 / 1e9  # IEEE-754 int(x * 1e9) == 488282 < 488283 regression case
        p42, p55 = PcoCameraHandle(m42), PcoCameraHandle(m55)
        p42.apply_initial_preset(fps=30)
        p55.apply_initial_preset(fps=30)
        p42.config.chain_order, p55.config.chain_order = 1, 2
        pool = CameraPool(scanner=lambda _: [p42, p55])
        cfgs = pool.scan()
        applied_30 = pool.apply_configs(cfgs, sync_mode="daisy_chain", global_fps=30)
        self.assertAlmostEqual(applied_30[0].effective_exposure_ms, applied_30[1].effective_exposure_ms, places=4)
        self.assertAlmostEqual(applied_30[0].effective_exposure_ms, 0.488283, places=5)
        self.assertAlmostEqual(applied_30[0].effective_delay_ms, 13.333, places=2)

        reapplied_30 = pool.apply_configs(applied_30, sync_mode="daisy_chain", global_fps=30)
        self.assertAlmostEqual(reapplied_30[0].effective_exposure_ms, applied_30[0].effective_exposure_ms, places=4)
        self.assertAlmostEqual(reapplied_30[0].effective_delay_ms, applied_30[0].effective_delay_ms, places=2)

        applied_25 = pool.apply_configs(reapplied_30, sync_mode="daisy_chain", global_fps=25)
        self.assertAlmostEqual(applied_25[0].effective_exposure_ms, applied_25[1].effective_exposure_ms, places=3)
        self.assertGreater(applied_25[0].effective_exposure_ms, 5.0)

    def test_acquisition_engine_and_diagnostics_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                DIAG.set_workspace(tmp)
                d1, d2 = _MockCamera("2001"), _MockCamera("2002")
                d1.downstream = d2
                handles = [PcoCameraHandle(d1), PcoCameraHandle(d2)]
                for idx, h in enumerate(handles, start=1):
                    h.apply_initial_preset(fps=25)
                    h.config.view_name = f"cam{idx}"
                    h.config.chain_order = idx
                    h.config.roi_preset = "512x512"
                    h.apply_config(h.config, sync_mode="daisy_chain", global_fps=25)

                engine = AcquisitionEngine(
                    handles,
                    SyncSettings(mode="daisy_chain", fps=25),
                    RecordingSettings(folder=tmp, prefix="dc", seconds=0.25, buffer_gib=0.5),
                )
                engine.run()
                self.assertEqual(engine.state, "Complete", engine.error)
                self.assertTrue(engine.path.name.startswith("dc_"))
                self.assertEqual(d1.conf["trigger"], "auto sequence")
                self.assertIn("external", d2.conf["trigger"])
                self.assertGreater(engine.pulses_sent, 0)
                self.assertEqual(engine.committed["cam1"], engine.pulses_sent)
                self.assertEqual(engine.committed["cam2"], engine.pulses_sent)

                report, _, _, _ = analyze_session(engine.path)
                self.assertEqual(report["verdict"], "PASS")
                self.assertTrue(report["overview"]["direct_index_safe"])

                diag_file = Path(tmp) / "logs" / "sessions" / f"{engine.path.stem}_diag.json"
                self.assertTrue(diag_file.exists())
                doc = json.loads(diag_file.read_text(encoding="utf-8"))
                self.assertEqual(doc["summary"]["pulses_sent"], engine.pulses_sent)

                bundle = DIAG.export_bundle(tmp)
                with zipfile.ZipFile(bundle, "r") as zf:
                    names = set(zf.namelist())
                self.assertIn("logs/multicam.log", names)
                self.assertIn(f"sessions/{diag_file.name}", names)
            finally:
                DIAG.close_file()

    def test_pico_gp6_start_end_marker_and_debug_logging(self):
        class _FakePicoSerial:
            def __init__(self, port, baud, timeout=2, write_timeout=2):
                self.port = port
                self.lines = deque()
                self.history = []
                self.running = False
                self.sent = 0
                self.total = 0
                self.period_us = 33333
                self.high_us = 100
                self.mask = 0
                self.marker_us = 0
                self.markers = 0
                self.devices = []

            def reset_input_buffer(self):
                self.lines.clear()

            def write(self, data: bytes):
                cmd = data.decode("ascii").strip()
                self.history.append(cmd)
                parts = cmd.split()
                verb = parts[0]
                if verb == "PING":
                    self.lines.append(b"OK MULTICAM6\n")
                elif verb == "STATUS":
                    state = "RUNNING" if self.running else "IDLE"
                    self.lines.append(f"OK {state} {self.sent}\n".encode("ascii"))
                elif verb == "MARKER":
                    pus = int(parts[1]) if len(parts) > 1 else 5000
                    self.lines.append(f"OK MARKER {pus}\n".encode("ascii"))
                elif verb == "START":
                    self.period_us = int(parts[1])
                    self.high_us = int(parts[2])
                    self.total = int(parts[3])
                    self.mask = int(parts[4])
                    self.marker_us = int(parts[5]) if len(parts) > 5 else 0
                    self.sent = 0
                    self.markers = 1 if self.marker_us > 0 else 0
                    self.running = True
                    # Emit target frames immediately onto bound mock cameras
                    n_emit = self.total if self.total > 0 else 3
                    base_ns = 1_700_000_000_000_000_000
                    for k in range(n_emit):
                        hw = base_ns + k * self.period_us * 1000
                        for dev in self.devices:
                            dev.fire(0, hw_ns=hw)
                        self.sent += 1
                    if self.total > 0:
                        self.running = False
                        if self.marker_us > 0:
                            self.markers += 1
                    self.lines.append(b"OK START\n")
                elif verb == "STOP":
                    if self.running:
                        self.running = False
                        if self.marker_us > 0 and self.sent > 0:
                            self.markers += 1
                    self.lines.append(b"OK STOP\n")
                elif verb == "DEBUG":
                    span_us = max(0, (self.sent - 1) * self.period_us + self.high_us) if self.markers >= 2 else 0
                    state = "RUNNING" if self.running else "IDLE"
                    self.lines.append(
                        f"OK state={state} sent={self.sent} total={self.total} "
                        f"period_us={self.period_us} high_us={self.high_us} mask={self.mask} "
                        f"marker_us={self.marker_us} markers={self.markers} span_us={span_us}\n".encode("ascii")
                    )
                else:
                    self.lines.append(b"ERR COMMAND\n")

            def readline(self) -> bytes:
                return self.lines.popleft() if self.lines else b""

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            try:
                DIAG.set_debug(True)
                DIAG.set_workspace(tmp)
                d1, d2 = _MockCamera("3001"), _MockCamera("3002")
                handles = [PcoCameraHandle(d1), PcoCameraHandle(d2)]
                for idx, h in enumerate(handles, start=1):
                    h.apply_initial_preset(fps=25)
                    h.config.view_name = f"cam{idx}"
                    h.config.gpio_slot = idx
                    h.config.roi_preset = "512x512"
                    h.apply_config(h.config, sync_mode="pico", global_fps=25)

                created_serials = []

                def fake_pico_factory(port):
                    def _ser_factory(p, baud, timeout=2, write_timeout=2):
                        s = _FakePicoSerial(p, baud, timeout, write_timeout)
                        s.devices = [d1, d2]
                        created_serials.append(s)
                        return s

                    return Pico(port, serial_factory=_ser_factory)

                # Test standalone GP6 marker command first
                p_test = fake_pico_factory("COM9")
                self.assertTrue(p_test.supports_marker)
                self.assertEqual(p_test.pulse_marker(5000), 5000)
                p_test.close()

                # Test full recording session: GP1+GP2 cameras + GP6 start/end marker
                engine = AcquisitionEngine(
                    handles,
                    SyncSettings(
                        mode="pico",
                        fps=25,
                        pico_port="COM9",
                        pulse_us=100,
                        pico_channels=[1, 2],
                        marker_enabled=True,
                        marker_pulse_us=5000,
                    ),
                    RecordingSettings(folder=tmp, prefix="eeg", seconds=0.2, buffer_gib=0.5),
                    pico_factory=fake_pico_factory,
                )
                engine.run()
                self.assertEqual(engine.state, "Complete", engine.error)
                self.assertEqual(engine.pulses_sent, 5)
                self.assertEqual(engine.committed["cam1"], 5)
                self.assertEqual(engine.committed["cam2"], 5)

                rec_ser = created_serials[-1]
                start_cmds = [c for c in rec_ser.history if c.startswith("START ")]
                self.assertEqual(len(start_cmds), 1)
                self.assertEqual(start_cmds[0], "START 40000 100 5 3 5000")
                self.assertEqual(rec_ser.markers, 2)

                # Verify .zarr root metadata stores Pico GP6 telemetry & multicam.log contains [pico] debug traces
                import zarr
                root = zarr.open_group(str(engine.path), mode="r")
                pico_meta = root.attrs["pico"]
                self.assertEqual(pico_meta["firmware"], "MULTICAM6")
                self.assertEqual(pico_meta["marker_pin"], "GP6")
                self.assertEqual(pico_meta["marker_pulse_us"], 5000)
                self.assertEqual(pico_meta["markers_emitted"], 2)
                self.assertGreater(pico_meta["hardware_span_us"], 0)

                DIAG.flush()
                log_text = (Path(tmp) / "logs" / "multicam.log").read_text(encoding="utf-8")
                self.assertIn("[pico]", log_text)
                self.assertIn("START 40000 100 5 3 5000", log_text)
                self.assertIn("gp6_markers=2", log_text)
            finally:
                DIAG.set_debug(False)
                DIAG.close_file()

    def test_timing_timebase_fallback_and_pacing_delay_tolerance(self):
        # Case 1: SDK rejects mixed ("us", "ns") timebases with 0xa00a3001 -> must fall back to ("us", "us")
        m_mix = _MockCamera("61000888", "pco.edge 5.5m USB")
        orig_set = m_mix.sdk.set_delay_exposure_time

        def _reject_mixed(delay, delay_tb, exposure, exposure_tb):
            if delay_tb != exposure_tb:
                raise ValueError("CameraException 0xa00a3001: mixed timebase rejected")
            return orig_set(delay, delay_tb, exposure, exposure_tb)

        m_mix.sdk.set_delay_exposure_time = _reject_mixed
        h_mix = PcoCameraHandle(m_mix)
        h_mix.apply_initial_preset(fps=30)
        cfg_mix = h_mix.apply_config(h_mix.config, sync_mode="daisy_chain", global_fps=30, is_chain_head=True)
        self.assertGreater(cfg_mix.effective_delay_ms, 0.5)
        self.assertEqual(m_mix.sdk._delay[1], m_mix.sdk._expos[1])

        # Case 2: SDK rejects any non-zero pacing delay with 0xa00a3001 -> must not crash scan/mode switch
        m_nodel = _MockCamera("61002364", "pco.edge 5.5m USB")
        orig_set2 = m_nodel.sdk.set_delay_exposure_time

        def _reject_nonzero_delay(delay, delay_tb, exposure, exposure_tb):
            if int(delay) > 0:
                raise ValueError("CameraException 0xa00a3001: non-zero delay unsupported")
            return orig_set2(delay, delay_tb, exposure, exposure_tb)

        m_nodel.sdk.set_delay_exposure_time = _reject_nonzero_delay
        h_nodel = PcoCameraHandle(m_nodel)
        h_nodel.apply_initial_preset(fps=30)
        cfg_nodel = h_nodel.apply_config(h_nodel.config, sync_mode="daisy_chain", global_fps=30, is_chain_head=True)
        self.assertEqual(cfg_nodel.effective_delay_ms, 0.0)

    def test_detect_pico_gp_slots(self):
        devs = [
            _MockCamera("61002364", "pco.edge 5.5m USB"),
            _MockCamera("61001654", "pco.edge 4.2m LT"),
            _MockCamera("61000888", "pco.edge 5.5m USB"),
        ]
        gp_wiring = {1: devs[1], 3: devs[2], 4: devs[0]}
        handles = [PcoCameraHandle(d) for d in devs]
        for h in handles:
            h.prepare_default_preset(fps=30)

        class _ProbePico:
            def __init__(self, port):
                self.port = port

            def start(self, period: int, high: int, count: int, slots, *, marker_us: int = 0):
                for ch in slots:
                    dev = gp_wiring.get(ch)
                    if dev is not None and dev.running and dev.hwio1_on:
                        dev.fire()

            def ensure_idle(self, timeout=1.0):
                return 1

            def close(self):
                pass

        slot_map, msg = detect_pico_gp_slots(handles, "COM3", pico_factory=_ProbePico)
        self.assertEqual(slot_map, {"61001654": 1, "61000888": 3, "61002364": 4})
        self.assertIn("Pico GP detected (3/3)", msg)

    def test_safe_sequential_stop_isolation(self):
        order = []

        class _StubHandle:
            def __init__(self, idx, fail=False):
                self.idx = idx
                self.fail = fail
                self.next_beat_ns = 123
                self.stopped = False

            def stop_stream(self):
                order.append(self.idx)
                if self.fail:
                    raise RuntimeError("wedged usb")
                self.stopped = True

        handles = [_StubHandle(1), _StubHandle(2, fail=True), _StubHandle(3)]
        stop_handles_safely(handles)
        self.assertEqual(order, [1, 2, 3])
        self.assertTrue(handles[0].stopped and handles[2].stopped)
        self.assertTrue(all(h.next_beat_ns == 0 for h in handles))

        # CameraPool.apply_configs(skip_failed=True) isolates 1 wedged USB camera so healthy cameras stay online
        ok_cam = _MockCamera("61001654", "pco.edge 4.2m LT")
        bad_cam = _MockCamera("61002364", "pco.edge 5.5m USB")
        h_ok, h_bad = PcoCameraHandle(ok_cam), PcoCameraHandle(bad_cam)
        h_ok.prepare_default_preset(fps=24)
        h_bad.prepare_default_preset(fps=24)

        def _fail_apply(*args, **kwargs):
            raise RuntimeError("CameraException 0xa0342005: USB 3.0 Timeout")

        h_bad.apply_config = _fail_apply
        pool = CameraPool(scanner=lambda _: [h_ok, h_bad])
        scanned = pool.scan(sync_mode="pico", configure_new=False)
        applied = pool.apply_configs(scanned, sync_mode="pico", global_fps=24, skip_failed=True)
        self.assertEqual([c.serial for c in applied], ["61001654"])
        self.assertNotIn("61002364", pool.handles)

        # Recording start_stream allocates 128-frame FIFO and falls back cleanly on memory/driver rejection
        fifo_cam = _MockCamera("61006017", "pco.edge 4.2m LT")
        tried_depths = []
        orig_record = fifo_cam.record

        def _cap_64(number_of_images=4, mode="ring buffer"):
            tried_depths.append((number_of_images, mode))
            if mode == "fifo" and number_of_images > 64:
                raise RuntimeError("Out of buffer memory")
            return orig_record(number_of_images=number_of_images, mode=mode)

        fifo_cam.record = _cap_64
        h_fifo = PcoCameraHandle(fifo_cam)
        h_fifo.start_stream(preview=False)
        self.assertTrue(h_fifo._fifo_stream)
        self.assertEqual(tried_depths, [(128, "fifo"), (64, "fifo")])
        h_fifo.stop_stream()

    def test_8bit_buffer_accounting_and_trimmed_writer_finish(self):
        d1 = _MockCamera("61001654", "pco.edge 4.2m LT")
        h1 = PcoCameraHandle(d1)
        h1.apply_initial_preset(fps=25)
        h1.config.view_name = "cam1"
        h1.config.bits = 8
        h1.config.black = 0
        h1.config.white = 4095
        h1.apply_config(h1.config, sync_mode="software", global_fps=25)

        frame_u8_bytes = h1.config.roi[2] * h1.config.roi[3]  # 1 byte per pixel for uint8
        with tempfile.TemporaryDirectory() as tmp:
            engine = AcquisitionEngine(
                [h1],
                SyncSettings(mode="software", fps=25),
                RecordingSettings(folder=tmp, prefix="u8", seconds=0.2, buffer_gib=0.05),
            )
            engine.run()
            self.assertEqual(engine.state, "Complete", engine.error)
            self.assertEqual(engine.committed["cam1"], 5)
            # 5 uint8 frames must account as 5 * 1 B/px (not 2 B/px)
            self.assertEqual(engine.buffer.peak, 5 * frame_u8_bytes)
            # Live/preview latest frame must remain raw uint16 so 8-bit Auto Levels & histograms are exact/idempotent
            self.assertIn("cam1", engine.latest)
            self.assertEqual(engine.latest["cam1"].dtype, np.uint16)
            from multicam_record.processing import sample_histogram
            from multicam_record.session import SessionReader, SessionWriter

            stats = sample_histogram(engine.latest["cam1"])
            self.assertEqual(stats["max_domain"], 65535)
            self.assertLess(stats["auto_white"], 4095)
            # While the persisted Zarr array is still uint8
            rec_reader = SessionReader(engine.path)
            self.assertEqual(rec_reader.frame("cam1", 0).dtype, np.uint8)

            # Verify SessionWriter.buffered_column + trimmed finish works cleanly

            class _F:
                def __init__(self, idx):
                    self.pixels = np.full((h1.config.roi[3], h1.config.roi[2]), idx, dtype=np.uint8)
                    self.hardware_time_ns = idx * 1000
                    self.host_monotonic_ns = idx * 1000
                    self.camera_frame_id = idx
                    self.trigger_id = idx

            wpath = Path(tmp) / "trim_test.zarr"
            w = SessionWriter(wpath, [h1.config], sync_mode="daisy_chain", target_fps=25, planned_count=5)
            w.append("cam1", [_F(1), _F(2), _F(3), _F(4)])
            self.assertEqual(list(w.buffered_column("cam1", "trigger_id")), [1, 2, 3, 4])
            # Simulate daisy-chain trim to 3 frames before finish()
            w.counts["cam1"] = 3
            w.finish("complete", "", 3)
            r = SessionReader(wpath)
            self.assertEqual(r.count("cam1"), 3)
            self.assertEqual(list(r.column("cam1", "trigger_id")), [1, 2, 3])

    def test_concurrent_multicam_shard_pipeline_integrity(self):
        from multicam_record.session import SessionReader, SessionWriter

        class _SmallBatchWriter(SessionWriter):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.batch = 4

        devs = [
            _MockCamera("61001654", "pco.edge 4.2m LT"),
            _MockCamera("61006017", "pco.edge 4.2m LT"),
            _MockCamera("61000888", "pco.edge 5.5m USB"),
        ]
        handles = []
        for idx, d in enumerate(devs, start=1):
            h = PcoCameraHandle(d)
            h.apply_initial_preset(fps=30)
            h.config.view_name = f"cam{idx}"
            h.config.bits = 8
            h.config.black = 0
            h.config.white = 4095
            h.config.roi = (0, 0, 128, 128)
            h.apply_config(h.config, sync_mode="software", global_fps=30)
            handles.append(h)

        with tempfile.TemporaryDirectory() as tmp:
            engine = AcquisitionEngine(
                handles,
                SyncSettings(mode="software", fps=30),
                RecordingSettings(folder=tmp, prefix="pipe", seconds=0.4, buffer_gib=0.2, compression=True),
                writer_factory=_SmallBatchWriter,
            )
            engine.run()
            self.assertEqual(engine.state, "Complete", engine.error)
            self.assertEqual(engine.pending_bytes, 0)
            self.assertEqual(engine.buffer.used, 0)
            reader = SessionReader(engine.path)
            for name in ("cam1", "cam2", "cam3"):
                n = reader.count(name)
                self.assertEqual(n, 12)
                tids = list(reader.column(name, "trigger_id"))
                self.assertEqual(tids, list(range(1, 13)))
                # Pixel values must stay strictly monotonic across concurrent shard batches
                means = [float(reader.frame(name, i).mean()) for i in range(n)]
                self.assertEqual(means, sorted(means))
                self.assertGreater(means[-1], means[0])


if __name__ == "__main__":
    unittest.main()
