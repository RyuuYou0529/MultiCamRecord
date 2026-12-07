"""Asynchronous, non-blocking diagnostics, rotating workspace logger, and post-session health reports."""
from collections import deque
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import platform
from queue import SimpleQueue
import shutil
import sys
import threading
import time
import traceback
import zipfile

import numpy as np

from .config import DEFAULT_WORKSPACE_DIR, workspace_logs_dir


def env_debug_override() -> bool:
    return os.environ.get("MULTICAM_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


def disk_free_gib(folder: str | Path | None) -> float | None:
    try:
        probe = Path(str(folder).strip()) if (folder and str(folder).strip()) else DEFAULT_WORKSPACE_DIR
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        if probe.exists():
            return shutil.disk_usage(probe).free / 2**30
    except Exception:
        pass
    return None


class _PcoBridgeHandler(logging.Handler):
    """Forward low-level pco SDK messages into DiagManager only outside high-rate streaming."""

    def __init__(self, manager: "DiagManager"):
        super().__init__(level=logging.INFO)
        self._mgr = manager

    def emit(self, record: logging.LogRecord) -> None:
        if not self._mgr.debug_enabled or self._mgr.streaming_active:
            return
        try:
            msg = record.getMessage()
            self._mgr.debug("pco", msg)
        except Exception:
            pass


class DiagManager:
    """
    Zero-blocking background logger writing to `<workspace>/logs/multicam.log`
    plus an in-memory ring buffer feeding the Recorder's scrolling Event Log tab.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._queue: SimpleQueue = SimpleQueue()
        self._ui_ring: deque[tuple[int, str]] = deque(maxlen=500)
        self._ui_seq = 0
        self._workspace: Path = DEFAULT_WORKSPACE_DIR
        self._log_file: Path | None = None
        self._file_handler: RotatingFileHandler | None = None
        self.debug_enabled: bool = env_debug_override()
        self.streaming_active: bool = False
        self._hooks_installed = False
        self._rate_window: dict[str, tuple[int, int]] = {}
        self._pco_handler = _PcoBridgeHandler(self)

        self._worker = threading.Thread(target=self._writer_loop, name="multicam-diag", daemon=True)
        self._worker.start()

    @property
    def log_path(self) -> Path:
        return workspace_logs_dir(self._workspace) / "multicam.log"

    @property
    def logs_dir(self) -> Path:
        return workspace_logs_dir(self._workspace)

    def install_crash_hooks(self) -> None:
        if self._hooks_installed:
            return
        self._hooks_installed = True
        prev_sys = sys.excepthook

        def _sys_hook(exc_type, exc_val, exc_tb):
            tb = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
            self.error("crash", f"Unhandled main exception: {exc_val}", traceback=tb)
            prev_sys(exc_type, exc_val, exc_tb)

        def _thread_hook(args):
            tb = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            tname = getattr(args.thread, "name", "worker")
            self.error("crash", f"Unhandled thread exception in {tname}: {args.exc_value}", traceback=tb)

        sys.excepthook = _sys_hook
        threading.excepthook = _thread_hook

        pco_logger = logging.getLogger("pco")
        if self._pco_handler not in pco_logger.handlers:
            pco_logger.addHandler(self._pco_handler)
        self._sync_pco_level()

    def _sync_pco_level(self) -> None:
        pco_logger = logging.getLogger("pco")
        want_verbose = self.debug_enabled and not self.streaming_active
        pco_logger.setLevel(logging.INFO if want_verbose else logging.WARNING)

    def set_debug(self, enabled: bool) -> None:
        enabled = bool(enabled or env_debug_override())
        if enabled != self.debug_enabled:
            self.debug_enabled = enabled
            self._sync_pco_level()
            self.info("diag", f"Debug mode {'enabled' if enabled else 'disabled'}")

    def set_streaming_active(self, active: bool) -> None:
        self.streaming_active = bool(active)
        self._sync_pco_level()

    def set_workspace(self, workspace_folder: str | Path | None) -> Path:
        target_ws = (
            Path(str(workspace_folder).strip())
            if (workspace_folder and str(workspace_folder).strip())
            else DEFAULT_WORKSPACE_DIR
        )
        log_dir = target_ws / "logs"
        target_log = log_dir / "multicam.log"
        if self._workspace == target_ws and self._log_file == target_log and self._file_handler is not None:
            return target_log
        self._workspace = target_ws
        self._queue.put(("__switch__", target_log))
        free_g = disk_free_gib(target_ws)
        self.info(
            "env",
            f"Workspace set to {target_ws}",
            os=platform.platform(),
            python=sys.version.split()[0],
            cpus=os.cpu_count(),
            disk_free_gib=round(free_g, 2) if free_g is not None else None,
            debug=self.debug_enabled,
        )
        return target_log

    def _emit(self, level: str, source: str, message: str, **data) -> None:
        now = datetime.now()
        ts_ui = now.strftime("%H:%M:%S.") + f"{now.microsecond // 1000:03d}"
        ts_file = now.strftime("%Y-%m-%d ") + ts_ui
        clean_data = {k: v for k, v in data.items() if v is not None}
        suffix = ""
        if clean_data:
            # Keep UI line readable while preserving full payload in the file log
            tb = clean_data.pop("traceback", None)
            if clean_data:
                try:
                    suffix = "  " + json.dumps(clean_data, ensure_ascii=False, default=str)
                except Exception:
                    suffix = f"  {clean_data}"
            if tb:
                clean_data["traceback"] = tb
        ui_line = f"{ts_ui} [{level:<5}] [{source}] {message}{suffix}"
        file_line = f"{ts_file} [{level:<5}] [{source}] {message}"
        if clean_data:
            try:
                file_line += " | " + json.dumps(clean_data, ensure_ascii=False, default=str)
            except Exception:
                file_line += f" | {clean_data}"

        with self._lock:
            self._ui_seq += 1
            self._ui_ring.append((self._ui_seq, ui_line))
        self._queue.put(("__line__", file_line))

    def info(self, source: str, message: str, **data) -> None:
        self._emit("INFO", source, message, **data)

    def warn(self, source: str, message: str, **data) -> None:
        self._emit("WARN", source, message, **data)

    def error(self, source: str, message: str, **data) -> None:
        self._emit("ERROR", source, message, **data)

    def debug(self, source: str, message: str, **data) -> None:
        if self.debug_enabled:
            self._emit("DEBUG", source, message, **data)

    def anomaly(self, key: str, source: str, message: str, **data) -> None:
        """Rate-limited debug/warn helper safe to call from acquisition workers (<= 5 entries/sec/key)."""
        if not self.debug_enabled:
            return
        sec = int(time.monotonic())
        with self._lock:
            prev_sec, cnt = self._rate_window.get(key, (0, 0))
            if sec != prev_sec:
                suppressed = max(0, cnt - 5) if prev_sec else 0
                self._rate_window[key] = (sec, 1)
            else:
                suppressed = 0
                cnt += 1
                self._rate_window[key] = (sec, cnt)
                if cnt > 5:
                    return
        if suppressed:
            data["suppressed_prev_sec"] = suppressed
        self._emit("WARN", source, message, **data)

    def drain_ui_lines(self, after_seq: int) -> tuple[int, list[str]]:
        with self._lock:
            if not self._ui_ring:
                return after_seq, []
            lines = [txt for seq, txt in self._ui_ring if seq > after_seq]
            return self._ui_ring[-1][0], lines

    def clear_ui_lines(self) -> int:
        with self._lock:
            self._ui_ring.clear()
            return self._ui_seq

    def flush(self, timeout: float = 1.0) -> None:
        done = threading.Event()
        self._queue.put(("__flush__", done))
        done.wait(timeout=timeout)

    def close_file(self, timeout: float = 1.0) -> None:
        done = threading.Event()
        self._queue.put(("__close__", done))
        done.wait(timeout=timeout)

    def _writer_loop(self) -> None:
        pending_early: list[str] = []
        while True:
            kind, payload = self._queue.get()
            if kind == "__switch__":
                target_log: Path = payload
                try:
                    target_log.parent.mkdir(parents=True, exist_ok=True)
                    if self._file_handler is not None:
                        self._file_handler.close()
                    self._file_handler = RotatingFileHandler(
                        target_log,
                        maxBytes=10 * 2**20,
                        backupCount=10,
                        encoding="utf-8",
                    )
                    self._log_file = target_log
                    for early in pending_early:
                        self._file_handler.stream.write(early + "\n")
                    if pending_early:
                        self._file_handler.stream.flush()
                        pending_early.clear()
                except Exception:
                    self._file_handler = None
            elif kind == "__line__":
                line: str = payload
                if self._file_handler is not None:
                    try:
                        rec = logging.LogRecord("multicam", logging.INFO, "", 0, line, (), None)
                        self._file_handler.emit(rec)
                    except Exception:
                        pass
                else:
                    if len(pending_early) < 300:
                        pending_early.append(line)
            elif kind == "__flush__":
                if self._file_handler is not None and self._file_handler.stream is not None:
                    try:
                        self._file_handler.stream.flush()
                    except Exception:
                        pass
                payload.set()
            elif kind == "__close__":
                if self._file_handler is not None:
                    try:
                        self._file_handler.flush()
                        self._file_handler.close()
                    except Exception:
                        pass
                    self._file_handler = None
                    self._log_file = None
                payload.set()

    def write_session_diagnostics(self, session_path: str | Path | None, engine) -> Path | None:
        """
        Compute a compact, self-contained JSON health report (< 30 KB) after clock stop
        so remote optical-table runs can be diagnosed without transferring multi-GB .zarr videos.
        """
        if session_path is None:
            return None
        spath = Path(session_path)
        if not spath.exists():
            return None
        try:
            from .session import SessionReader

            reader = SessionReader(spath)
            ra = dict(reader.root.attrs)
            pulses = int(ra.get("pulses_sent", 0))
            cam_reports = {}
            cam_maps = {}

            for name in reader.names:
                grp = reader.cameras[name]
                ca = dict(grp.attrs)
                n = reader.count(name)
                tid = reader.column(name, "trigger_id")
                fid = reader.column(name, "camera_frame_id")
                hw = reader.column(name, "hardware_time_ns")
                cam_maps[name] = (tid, hw)

                missing = sorted(set(range(1, pulses + 1)) - set(tid.tolist())) if (pulses and len(tid)) else []
                dfid = np.diff(fid) if len(fid) > 1 else np.array([], dtype=np.int64)
                fid_jumps = np.where(dfid != 1)[0].tolist()

                dt_stats = {}
                if len(hw) > 1:
                    contig = (np.diff(tid) == 1) if (len(tid) == len(hw) and pulses > 0) else np.ones(len(hw) - 1, dtype=bool)
                    dt_c = (np.diff(hw) / 1e6)[contig] if contig.any() else (np.diff(hw) / 1e6)
                    if len(dt_c):
                        dt_stats = {
                            "contiguous_pairs": int(len(dt_c)),
                            "min_ms": round(float(dt_c.min()), 3),
                            "p01_ms": round(float(np.percentile(dt_c, 1)), 3),
                            "p50_ms": round(float(np.median(dt_c)), 3),
                            "mean_ms": round(float(dt_c.mean()), 3),
                            "std_ms": round(float(dt_c.std()), 3),
                            "p99_ms": round(float(np.percentile(dt_c, 99)), 3),
                            "max_ms": round(float(dt_c.max()), 3),
                        }

                brightness = {}
                if n > 0:
                    sample_idxs = sorted({0, n // 2, n - 1})
                    vals = [reader.frame(name, i)[::4, ::4] for i in sample_idxs]
                    merged = np.stack(vals)
                    q01, q50, q99 = np.percentile(merged, [1, 50, 99])
                    brightness = {
                        "dtype": str(merged.dtype),
                        "min": int(merged.min()),
                        "p01": round(float(q01), 1),
                        "p50": round(float(q50), 1),
                        "p99": round(float(q99), 1),
                        "max": int(merged.max()),
                    }

                cam_reports[name] = {
                    "serial": ca.get("serial"),
                    "model": ca.get("model"),
                    "roi": ca.get("roi"),
                    "binning": ca.get("binning"),
                    "bits": ca.get("bits"),
                    "black": ca.get("black"),
                    "white": ca.get("white"),
                    "gamma": ca.get("gamma", 1.0),
                    "effective_exposure_ms": ca.get("effective_exposure_ms"),
                    "estimated_fps": ca.get("estimated_fps"),
                    "committed": n,
                    "missing_count": len(missing),
                    "missing_first_80": missing[:80],
                    "camera_frame_id_jumps": fid_jumps[:40],
                    "dt_hw": dt_stats,
                    "brightness_sample": brightness,
                    "camera_configuration": ca.get("camera_configuration"),
                }

            sync_pairs = {}
            if len(reader.names) >= 2 and pulses > 0:
                ref_name = reader.names[0]
                rtid, rhw = cam_maps[ref_name]
                rmap = dict(zip(rtid.tolist(), rhw.tolist()))
                for other in reader.names[1:]:
                    otid, ohw = cam_maps[other]
                    omap = dict(zip(otid.tolist(), ohw.tolist()))
                    common = sorted(set(rtid.tolist()) & set(otid.tolist()))
                    if len(common) > 2:
                        t_arr = np.asarray(common, dtype=float)
                        skew_us = np.asarray([(omap[t] - rmap[t]) / 1e3 for t in common])
                        slope, intercept = np.polyfit(t_arr, skew_us, 1)
                        resid = skew_us - (slope * t_arr + intercept)
                        abs_r = np.abs(resid)
                        sync_pairs[f"{ref_name}_vs_{other}"] = {
                            "common_frames": len(common),
                            "crystal_drift_us_per_frame": round(float(slope), 4),
                            "std_us": round(float(np.std(resid)), 2),
                            "p50_abs_us": round(float(np.median(abs_r)), 2),
                            "p95_abs_us": round(float(np.percentile(abs_r, 95)), 2),
                            "p99_abs_us": round(float(np.percentile(abs_r, 99)), 2),
                            "max_abs_us": round(float(np.max(abs_r)), 2),
                        }

            doc = {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "session_name": spath.name,
                "environment": {
                    "os": platform.platform(),
                    "python": sys.version.split()[0],
                    "cpus": os.cpu_count(),
                    "disk_free_gib": round(disk_free_gib(spath.parent) or 0.0, 2),
                },
                "summary": {
                    "state": ra.get("state"),
                    "reason": ra.get("reason", ""),
                    "sync_mode": ra.get("sync_mode"),
                    "target_fps": ra.get("target_fps"),
                    "period_us": ra.get("period_us"),
                    "pulses_sent": pulses,
                    "received": ra.get("received"),
                    "committed": ra.get("committed"),
                    "dropped": ra.get("dropped"),
                    "buffer_peak_mib": round(float(ra.get("buffer_peak_bytes", 0)) / 2**20, 2),
                    "events": ra.get("events", []),
                },
                "cameras": cam_reports,
                "inter_camera_sync": sync_pairs,
            }

            payload = json.dumps(doc, indent=2, ensure_ascii=False, default=str)
            # Save inside .zarr AND in <workspace>/logs/sessions/
            (spath / "session_diag.json").write_text(payload, encoding="utf-8")
            sessions_dir = workspace_logs_dir(spath.parent) / "sessions"
            sessions_dir.mkdir(parents=True, exist_ok=True)
            out_diag = sessions_dir / f"{spath.stem}_diag.json"
            out_diag.write_text(payload, encoding="utf-8")

            drop_total = sum((ra.get("dropped") or {}).values())
            sync_note = ""
            if sync_pairs:
                first_pair = next(iter(sync_pairs.values()))
                sync_note = f", sync_std={first_pair['std_us']}us (max={first_pair['max_abs_us']}us)"
            self.info(
                "diag",
                f"Session report saved: {out_diag.name} (pulses={pulses}, total_drop={drop_total}{sync_note})",
            )
            return out_diag
        except Exception as exc:
            self.warn("diag", f"Failed to write session diagnostics: {exc}")
            return None

    def export_bundle(self, workspace_folder: str | Path | None, rig_path: str | Path | None = None) -> Path:
        """Package rotating logs, recent session_diag.json reports, and rig.toml into a compact .zip."""
        log_dir = workspace_logs_dir(workspace_folder)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.flush(timeout=1.5)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        bundle_path = log_dir / f"diag_{stamp}.zip"
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for log_f in sorted(log_dir.glob("multicam.log*")):
                if log_f.is_file():
                    zf.write(log_f, arcname=f"logs/{log_f.name}")
            sess_dir = log_dir / "sessions"
            if sess_dir.exists():
                recent = sorted(sess_dir.glob("*_diag.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:15]
                for df in recent:
                    zf.write(df, arcname=f"sessions/{df.name}")
            if rig_path and Path(rig_path).exists():
                zf.write(Path(rig_path), arcname="rig.toml")
        self.info("diag", f"Exported diagnostic bundle: {bundle_path}")
        return bundle_path


DIAG = DiagManager()
