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
from multicam_record.camera import PcoCameraHandle
from multicam_record.diagnostics import DIAG
from multicam_record.engine import AcquisitionEngine
from multicam_record.schema import RecordingSettings, SyncSettings
from multicam_record.sync import detect_daisy_chain, period_from_fps, validate_pico_trigger


class _MockSdk:
    def __init__(self, dev):
        self.dev = dev

    def set_timeouts(self, **kwargs):
        pass

    def get_recording_state(self):
        return {"recording state": "on" if self.dev.running else "off"}

    def set_recording_state(self, state):
        self.dev.running = state == "on"

    def get_camera_setup(self, key):
        return {"setup": "rolling shutter"}

    def get_coc_runtime(self):
        return {"coc runtime": self.dev.conf["delay time"] + max(0.020, self.dev.conf["exposure time"])}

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
    def __init__(self, serial: str):
        self.camera_serial = int(serial)
        self.camera_name = "pco.edge 4.2m LT"
        self.description = {
            "max width": 2048,
            "max height": 2048,
            "min width": 64,
            "min height": 16,
            "roi steps": (4, 1),
            "roi is horz symmetric": False,
            "roi is vert symmetric": True,
            "binning horz vec": [1, 2, 4],
            "binning vert vec": [1, 2, 4],
            "has average binning": False,
            "min exposure time": 0.0001,
            "max exposure time": 5.0,
            "min delay time": 0.0,
            "max delay time": 5.0,
            "pixelrates": [110_000_000],
            "bit resolution": 16,
            "has acquire": True,
            "has metadata": True,
            "has timestamp": True,
        }
        self.conf = {
            "roi": (1, 1, 2048, 2048),
            "exposure time": 0.002,
            "delay time": 0.0,
            "pixel rate": 110_000_000,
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
            if self.downstream.running and self.downstream.hwio1_on:
                self.downstream.fire(depth + 1, hw_ns=hw_ns)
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


if __name__ == "__main__":
    unittest.main()
