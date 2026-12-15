import argparse
from pathlib import Path
import sys
from threading import Event, Lock, Thread
import time

from .common import AdaptiveGallery, C, JumpSlider, LevelControls, W, button, spin, style
from ..analyze import analyze_session, compute_session_analysis
from ..config import DEFAULT_WORKSPACE_DIR, load_rig_profile
from ..diagnostics import DIAG
from ..processing import sample_histogram
from ..session import (
    EXPORT_CODECS,
    EXPORT_CONTAINERS,
    EXPORT_PRESETS,
    ExportCancelled,
    Inspector,
    _safe_file_stem,
    detect_hw_encoder,
)


def _fmt_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec >= 3600:
        return f"{sec // 3600}h {(sec % 3600) // 60:02d}m"
    if sec >= 60:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec}s"


class _FrameLoader(C.QObject):
    """Single-slot latest-wins background frame loader so NAS reads never block the UI thread."""

    frames_ready = C.Signal(int, int, int, object, object)
    read_failed = C.Signal(int, int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = Lock()
        self._wake = Event()
        self._stop = False
        self._pending: tuple[int, int, Inspector, int, list[str], dict[str, int | None]] | None = None
        self._thread = Thread(target=self._loop, name="mc-inspect-io", daemon=True)
        self._thread.start()

    def submit(
        self,
        epoch: int,
        gen: int,
        data: Inspector,
        tick: int,
        names: list[str],
        indices: dict[str, int | None],
    ) -> None:
        with self._lock:
            if self._stop:
                return
            self._pending = (epoch, gen, data, tick, list(names), dict(indices))
        self._wake.set()

    def clear(self) -> None:
        with self._lock:
            self._pending = None

    def stop(self) -> None:
        with self._lock:
            self._stop = True
            self._pending = None
        self._wake.set()
        self._thread.join(timeout=1.5)

    def _loop(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            while True:
                with self._lock:
                    if self._stop:
                        return
                    job = self._pending
                    self._pending = None
                if job is None:
                    break
                epoch, gen, data, tick, names, indices = job
                try:
                    if hasattr(data.session, "frames_batch"):
                        frames = data.session.frames_batch([(n, indices[n]) for n in names])
                    else:
                        frames = {
                            n: (None if indices[n] is None else data.session.frame(n, indices[n]))
                            for n in names
                        }
                except Exception as exc:
                    with self._lock:
                        if self._stop:
                            return
                    self.read_failed.emit(epoch, gen, str(exc))
                    continue
                with self._lock:
                    if self._stop:
                        return
                self.frames_ready.emit(epoch, gen, tick, names, frames)


class SessionAnalysisDialog(W.QDialog):
    """Popup displaying an in-memory 3D consistency audit with optional JSON/PNG export."""

    save_done = C.Signal(bool, str)

    def __init__(
        self,
        parent,
        report: dict,
        text_summary: str,
        *,
        session_path: Path,
        reader=None,
        preloaded: dict | None = None,
    ):
        super().__init__(parent)
        self._session_path = Path(session_path)
        self._reader = reader
        self._preloaded = preloaded
        self._text_summary = text_summary
        self._save_thread: Thread | None = None

        self.setWindowTitle(f"Session Analysis · {report.get('session_name', self._session_path.name)}")
        self.resize(860, 620)

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        ov = report.get("overview") or {}
        ps = report.get("parameters") or {}
        pw = (report.get("correspondence") or {}).get("pairwise_sync") or {}
        dy = report.get("drops_and_yield") or {}
        mv = dy.get("multi_view_yield") or {}
        unif = report.get("uniformity") or {}

        verdict = str(report.get("verdict", "UNKNOWN"))
        verdict_colors = {
            "PASS": ("#15803d", "#ecfdf5", "#86efac"),
            "WARN": ("#b45309", "#fffbeb", "#fcd34d"),
            "FAIL": ("#b91c1c", "#fef2f2", "#fca5a5"),
        }
        fg, bg, bd = verdict_colors.get(verdict, ("#334155", "#f8fafc", "#cbd5e1"))

        header = W.QFrame()
        header.setStyleSheet(
            f"QFrame {{ background: {bg}; border: 1px solid {bd}; border-radius: 6px; }}"
        )
        hl = W.QVBoxLayout(header)
        hl.setContentsMargins(12, 10, 12, 10)
        hl.setSpacing(6)

        top_row = W.QHBoxLayout()
        pill = W.QLabel(f" {verdict} ")
        pill.setStyleSheet(
            f"background: {fg}; color: white; border: none; border-radius: 4px; "
            "padding: 2px 10px; font-weight: 700; font-size: 13px;"
        )
        top_row.addWidget(pill)

        safe_txt = "Direct-Index Safe: YES" if ov.get("direct_index_safe") else "Direct-Index Safe: NO (use trigger_id)"
        lbl_headline = W.QLabel(
            f"<b>{report.get('session_name', '')}</b>   ·   "
            f"{ov.get('sync_mode', '?')} @ {ov.get('target_fps', 0):g} Hz   ·   "
            f"{ov.get('duration_s', 0):.2f} s   ·   {safe_txt}"
        )
        lbl_headline.setStyleSheet("border: none; background: transparent;")
        lbl_headline.setWordWrap(True)
        top_row.addWidget(lbl_headline, 1)
        hl.addLayout(top_row)

        notes = report.get("notes") or []
        if notes:
            lbl_notes = W.QLabel("  •  ".join(str(n) for n in notes))
            lbl_notes.setStyleSheet(f"color: {fg}; border: none; background: transparent;")
            lbl_notes.setWordWrap(True)
            hl.addWidget(lbl_notes)
        layout.addWidget(header)

        # Compact key-metric summary bar
        max_sync_std = max((float(v.get("std_us", 0.0)) for v in pw.values()), default=0.0)
        max_sync_peak = max((float(v.get("max_abs_us", 0.0)) for v in pw.values()), default=0.0)
        sync_txt = f"std ≤ {max_sync_std:.1f} µs · max {max_sync_peak:.1f} µs" if pw else "N/A"

        ifi_stds = [float(u["ifi_std_us"]) for u in unif.values() if "ifi_std_us" in u]
        ifi_devs = [float(u["ifi_max_abs_dev_ms"]) for u in unif.values() if "ifi_max_abs_dev_ms" in u]
        ifi_txt = (
            f"std ≤ {max(ifi_stds):.1f} µs · max |Δt| {max(ifi_devs):.3f} ms"
            if ifi_stds
            else "N/A"
        )

        if mv:
            yield_txt = (
                f"{mv.get('all_views_valid_pulses', 0):,}/{mv.get('total_pulses', 0):,} "
                f"({mv.get('all_views_valid_pct', 0.0):.2f}%)"
            )
        else:
            total_drops = sum(int(d.get("missing_count", 0)) for d in (dy.get("per_camera") or {}).values())
            yield_txt = f"Drops: {total_drops}"

        metrics = W.QLabel(
            f"All-Views Yield: {yield_txt}   |   "
            f"Cross-View Sync: {sync_txt}   |   "
            f"IFI Uniformity: {ifi_txt}   |   "
            f"Exp Offset: {float(ps.get('exposure_midpoint_shift_ms', 0.0)):.3f} ms"
        )
        metrics.setObjectName("telemetryBox")
        metrics.setWordWrap(True)
        layout.addWidget(metrics)

        self.report_box = W.QPlainTextEdit()
        self.report_box.setObjectName("eventLog")
        self.report_box.setReadOnly(True)
        self.report_box.setLineWrapMode(W.QPlainTextEdit.LineWrapMode.NoWrap)
        self.report_box.setPlainText(text_summary)
        layout.addWidget(self.report_box, 1)

        footer = W.QHBoxLayout()
        footer.setSpacing(8)
        self.lbl_status = W.QLabel("")
        self.lbl_status.setObjectName("subtle")
        footer.addWidget(self.lbl_status, 1)

        self.btn_copy = button("Copy Report", self._copy_text)
        self.btn_save = button("Save JSON & Plot", self._save_full)
        self.btn_close = button("Close", self.accept, object_name="primary")
        footer.addWidget(self.btn_copy)
        footer.addWidget(self.btn_save)
        footer.addWidget(self.btn_close)
        layout.addLayout(footer)

        self.save_done.connect(self._on_save_done)

    def _copy_text(self) -> None:
        app = W.QApplication.instance()
        if app is not None:
            app.clipboard().setText(self._text_summary)
            self.lbl_status.setText("Report copied to clipboard.")

    def _save_full(self) -> None:
        if self._save_thread and self._save_thread.is_alive():
            return
        self.btn_save.setEnabled(False)
        self.btn_close.setEnabled(False)
        self.lbl_status.setText("Generating analysis.json & analysis.png...")

        def run():
            try:
                _, _, json_path, png_path = analyze_session(
                    self._session_path,
                    reader=self._reader,
                    preloaded=self._preloaded,
                )
                msg = f"Saved {json_path.name} & {png_path.name} in {json_path.parent}"
                ok = True
            except Exception as exc:
                msg = f"Save failed: {exc}"
                ok = False
            try:
                self.save_done.emit(ok, msg)
            except RuntimeError:
                pass

        self._save_thread = Thread(target=run, name="mc-analyze-save", daemon=True)
        self._save_thread.start()

    def _on_save_done(self, ok: bool, message: str) -> None:
        self.btn_save.setEnabled(True)
        self.btn_close.setEnabled(True)
        self.lbl_status.setText(message)

    def closeEvent(self, event) -> None:
        if self._save_thread and self._save_thread.is_alive():
            event.ignore()
            self.lbl_status.setText("Finishing report export...")
        else:
            event.accept()


class ExportVideoDialog(W.QDialog):
    """Configure standalone per-camera video export with Python-style [start:stop:step] slicing."""

    def __init__(
        self,
        parent,
        data: Inspector,
        checked_views: list[str],
        current_tick: int,
    ):
        super().__init__(parent)
        self._data = data
        self._current_tick = max(0, min(max(0, data.length - 1), int(current_tick)))
        self.setWindowTitle(f"Export Video · {Path(data.session.path).name}")
        self.setMinimumWidth(540)

        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        # 1. Views (standalone per camera, no stitching)
        grp_views = W.QGroupBox("Views (one standalone file per camera, no stitching)")
        v_row = W.QHBoxLayout(grp_views)
        v_row.setSpacing(10)
        self.view_checks: dict[str, W.QCheckBox] = {}
        selected_set = set(checked_views) if checked_views else set(data.session.names)
        for name in data.session.names:
            chk = W.QCheckBox(name)
            chk.setChecked(name in selected_set)
            chk.toggled.connect(self._refresh_preview)
            self.view_checks[name] = chk
            v_row.addWidget(chk)
        v_row.addStretch()
        layout.addWidget(grp_views)

        # 2. Slice Range: frames[start:stop:step] (0-based, half-open)
        grp_slice = W.QGroupBox("Frame Range · Python Slice [start : stop : step] (0-based, half-open)")
        s_layout = W.QVBoxLayout(grp_slice)
        s_layout.setSpacing(8)
        s_grid = W.QGridLayout()
        s_grid.setHorizontalSpacing(8)
        s_grid.setVerticalSpacing(6)

        n_total = max(1, data.length)
        self.sp_start = spin(0, max(0, n_total - 1), 0)
        self.sp_stop = spin(1, n_total, n_total)
        self.sp_step = spin(1, n_total, 1)
        for sp in (self.sp_start, self.sp_stop, self.sp_step):
            sp.valueChanged.connect(self._refresh_preview)

        btn_cur_start = button("Use Current", lambda: self.sp_start.setValue(self._current_tick))
        btn_cur_stop = button("Use Current + 1", lambda: self.sp_stop.setValue(min(n_total, self._current_tick + 1)))

        s_grid.addWidget(W.QLabel("Start (inclusive)"), 0, 0)
        s_grid.addWidget(self.sp_start, 0, 1)
        s_grid.addWidget(btn_cur_start, 0, 2)
        s_grid.addWidget(W.QLabel("Stop (exclusive)"), 1, 0)
        s_grid.addWidget(self.sp_stop, 1, 1)
        s_grid.addWidget(btn_cur_stop, 1, 2)
        s_grid.addWidget(W.QLabel("Step (stride)"), 2, 0)
        s_grid.addWidget(self.sp_step, 2, 1)
        lbl_step_hint = W.QLabel("1 = all frames, 2 = keep every 2nd frame")
        lbl_step_hint.setObjectName("subtle")
        s_grid.addWidget(lbl_step_hint, 2, 2)
        s_grid.setColumnStretch(2, 1)
        s_layout.addLayout(s_grid)

        self.lbl_slice_info = W.QLabel("")
        self.lbl_slice_info.setObjectName("telemetryBox")
        s_layout.addWidget(self.lbl_slice_info)
        layout.addWidget(grp_slice)

        # 3. Format & Codec
        grp_enc = W.QGroupBox("Format & Compression")
        enc_form = W.QFormLayout(grp_enc)
        enc_form.setSpacing(8)

        self.cb_codec = W.QComboBox()
        for key, spec in EXPORT_CODECS.items():
            self.cb_codec.addItem(spec["label"], key)
        self.cb_codec.setCurrentIndex(max(0, self.cb_codec.findData("h265")))

        self.cb_container = W.QComboBox()
        self.sp_crf = spin(0, 51, 18)
        self.sp_crf.setToolTip("Lower = higher quality (0=lossless, 18=high quality, 23=default)")
        self.cb_preset = W.QComboBox()
        for p in EXPORT_PRESETS:
            self.cb_preset.addItem(p, p)
        self.cb_preset.setCurrentIndex(max(0, self.cb_preset.findData("veryfast")))

        self.cb_fps_mode = W.QComboBox()
        self.cb_fps_mode.addItem("Keep Real-Time Speed (orig FPS / step)", "realtime")
        self.cb_fps_mode.addItem("Keep Original FPS (step× timelapse)", "original")

        n_cams_max = max(1, len(data.session.names))
        default_par = min(n_cams_max, 2) if detect_hw_encoder("h265") else n_cams_max
        self.sp_parallel = spin(1, n_cams_max, default_par)
        self.sp_parallel.setToolTip("Number of camera videos to encode concurrently")
        self.chk_hw = W.QCheckBox("Use GPU hardware encoder (if available)")
        self.chk_hw.setChecked(True)

        perf_row = W.QHBoxLayout()
        perf_row.setSpacing(10)
        perf_row.addWidget(self.sp_parallel)
        perf_row.addWidget(self.chk_hw, 1)

        enc_form.addRow("Codec", self.cb_codec)
        enc_form.addRow("Container", self.cb_container)
        enc_form.addRow("Quality (CRF)", self.sp_crf)
        enc_form.addRow("Speed Preset", self.cb_preset)
        enc_form.addRow("Step FPS Mode", self.cb_fps_mode)
        enc_form.addRow("Parallel Cams", perf_row)
        layout.addWidget(grp_enc)

        # 4. Output Location
        grp_out = W.QGroupBox("Output Location")
        out_layout = W.QVBoxLayout(grp_out)
        out_layout.setSpacing(8)
        out_form = W.QFormLayout()
        out_form.setSpacing(8)

        dir_row = W.QHBoxLayout()
        dir_row.setSpacing(6)
        self.ed_dir = W.QLineEdit(str(Path(data.session.path).parent))
        dir_row.addWidget(self.ed_dir, 1)
        dir_row.addWidget(button("Browse...", self._browse_dir))
        out_form.addRow("Folder", dir_row)

        self.ed_prefix = W.QLineEdit(Path(data.session.path).stem)
        out_form.addRow("Prefix", self.ed_prefix)
        out_layout.addLayout(out_form)

        opt_row = W.QHBoxLayout()
        self.chk_manifest = W.QCheckBox("Write export manifest JSON")
        self.chk_manifest.setChecked(True)
        self.chk_overwrite = W.QCheckBox("Overwrite existing files")
        self.chk_overwrite.setChecked(False)
        opt_row.addWidget(self.chk_manifest)
        opt_row.addSpacing(12)
        opt_row.addWidget(self.chk_overwrite)
        opt_row.addStretch()
        out_layout.addLayout(opt_row)

        self.lbl_files = W.QLabel("")
        self.lbl_files.setObjectName("subtle")
        self.lbl_files.setWordWrap(True)
        out_layout.addWidget(self.lbl_files)
        layout.addWidget(grp_out)

        self.lbl_warn = W.QLabel("")
        self.lbl_warn.setStyleSheet("color: #b91c1c;")
        self.lbl_warn.setWordWrap(True)
        self.lbl_warn.hide()
        layout.addWidget(self.lbl_warn)

        btns = W.QDialogButtonBox(
            W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel
        )
        ok_btn = btns.button(W.QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("Export")
            ok_btn.setObjectName("primary")
        btns.accepted.connect(self._validate_and_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self.cb_codec.currentIndexChanged.connect(self._on_codec_changed)
        self.cb_container.currentIndexChanged.connect(self._refresh_preview)
        self.cb_fps_mode.currentIndexChanged.connect(self._refresh_preview)
        self.ed_dir.textChanged.connect(self._refresh_preview)
        self.ed_prefix.textChanged.connect(self._refresh_preview)
        self.chk_manifest.toggled.connect(self._refresh_preview)
        self.chk_overwrite.toggled.connect(self._refresh_preview)

        self._on_codec_changed()

    def _browse_dir(self) -> None:
        start_dir = self.ed_dir.text().strip() or str(Path(self._data.session.path).parent)
        chosen = W.QFileDialog.getExistingDirectory(self, "Select Export Directory", start_dir)
        if chosen:
            self.ed_dir.setText(chosen)

    def _on_codec_changed(self) -> None:
        codec_key = str(self.cb_codec.currentData() or "h265")
        spec = EXPORT_CODECS[codec_key]
        prev_cont = self.cb_container.currentData()
        with C.QSignalBlocker(self.cb_container):
            self.cb_container.clear()
            for cont_key in spec["containers"]:
                self.cb_container.addItem(EXPORT_CONTAINERS[cont_key]["label"], cont_key)
            idx = self.cb_container.findData(prev_cont)
            self.cb_container.setCurrentIndex(idx if idx >= 0 else 0)
        self.sp_crf.setEnabled(bool(spec["supports_crf"]))
        self.cb_preset.setEnabled(bool(spec["supports_preset"]))
        if spec["supports_crf"] and self.sp_crf.value() == 0:
            self.sp_crf.setValue(int(spec["default_crf"]))
        hw_name = detect_hw_encoder(codec_key) if not spec["lossless"] else None
        if hw_name:
            self.chk_hw.setText(f"GPU Hardware Acceleration ({hw_name})")
            self.chk_hw.setEnabled(True)
        elif spec["lossless"]:
            self.chk_hw.setText("GPU Hardware Acceleration (CPU lossless only)")
            self.chk_hw.setEnabled(False)
        else:
            self.chk_hw.setText("GPU Hardware Acceleration (not available · using CPU)")
            self.chk_hw.setEnabled(False)
        self._refresh_preview()

    def _selected_views(self) -> list[str]:
        return [n for n, chk in self.view_checks.items() if chk.isChecked()]

    def _refresh_preview(self) -> None:
        start = self.sp_start.value()
        stop = self.sp_stop.value()
        step = self.sp_step.value()
        ticks = self._data.slice_ticks(start, stop, step)
        fps_mode = str(self.cb_fps_mode.currentData() or "realtime")
        if len(ticks) > 0:
            rate = float(self._data.export_rate(ticks, fps_mode=fps_mode))
            dur_s = len(ticks) / rate if rate > 0 else 0.0
            self.lbl_slice_info.setText(
                f"frames[{ticks.start}:{ticks.stop}:{ticks.step}]  →  "
                f"{len(ticks):,} frames  ·  {rate:.2f} fps  ·  {dur_s:.2f} s"
            )
            self.lbl_slice_info.setStyleSheet("")
        else:
            self.lbl_slice_info.setText(f"frames[{start}:{stop}:{step}]  →  0 frames (Start must be < Stop)")
            self.lbl_slice_info.setStyleSheet("color: #b91c1c;")

        views = self._selected_views()
        cont_key = str(self.cb_container.currentData() or "mp4")
        ext = EXPORT_CONTAINERS[cont_key]["ext"]
        default_prefix = Path(self._data.session.path).stem
        prefix = _safe_file_stem(self.ed_prefix.text(), default_prefix)
        if not views:
            self.lbl_files.setText("No cameras selected.")
        else:
            names_preview = [f"{prefix}_{_safe_file_stem(n, n)}{ext}" for n in views]
            if len(names_preview) <= 3:
                joined = ", ".join(names_preview)
            else:
                joined = f"{names_preview[0]}, {names_preview[1]}, ... , {names_preview[-1]}"
            extra = f" + {prefix}_manifest.json" if self.chk_manifest.isChecked() else ""
            self.lbl_files.setText(f"Output ({len(views)} file(s)): {joined}{extra}")
        self.lbl_warn.hide()

    def _validate_and_accept(self) -> None:
        views = self._selected_views()
        if not views:
            self.lbl_warn.setText("Select at least one camera view.")
            self.lbl_warn.show()
            return
        ticks = self._data.slice_ticks(self.sp_start.value(), self.sp_stop.value(), self.sp_step.value())
        if len(ticks) == 0:
            self.lbl_warn.setText("Slice selects 0 frames: Start must be smaller than Stop.")
            self.lbl_warn.show()
            return
        out_dir_txt = self.ed_dir.text().strip()
        if not out_dir_txt:
            self.lbl_warn.setText("Choose an output directory.")
            self.lbl_warn.show()
            return
        if not self.chk_overwrite.isChecked():
            out_dir = Path(out_dir_txt)
            cont_key = str(self.cb_container.currentData() or "mp4")
            ext = EXPORT_CONTAINERS[cont_key]["ext"]
            default_prefix = Path(self._data.session.path).stem
            prefix = _safe_file_stem(self.ed_prefix.text(), default_prefix)
            targets = [out_dir / f"{prefix}_{_safe_file_stem(n, n)}{ext}" for n in views]
            if self.chk_manifest.isChecked():
                targets.append(out_dir / f"{prefix}_manifest.json")
            existing = [p.name for p in targets if p.exists()]
            if existing:
                self.lbl_warn.setText(
                    f"File already exists: {existing[0]} (change Prefix/Folder or enable Overwrite)."
                )
                self.lbl_warn.show()
                return
        self.accept()

    def export_options(self) -> dict:
        return dict(
            out_dir=Path(self.ed_dir.text().strip()),
            names=self._selected_views(),
            start=int(self.sp_start.value()),
            stop=int(self.sp_stop.value()),
            step=int(self.sp_step.value()),
            container=str(self.cb_container.currentData() or "mp4"),
            codec=str(self.cb_codec.currentData() or "h265"),
            crf=int(self.sp_crf.value()),
            preset=str(self.cb_preset.currentData() or "veryfast"),
            fps_mode=str(self.cb_fps_mode.currentData() or "realtime"),
            prefix=self.ed_prefix.text().strip() or Path(self._data.session.path).stem,
            overwrite=bool(self.chk_overwrite.isChecked()),
            write_manifest=bool(self.chk_manifest.isChecked()),
            parallel=int(self.sp_parallel.value()),
            hw_accel=bool(self.chk_hw.isEnabled() and self.chk_hw.isChecked()),
        )


class InspectorWindow(W.QMainWindow):
    analysis_ready = C.Signal(int, object, str)
    analysis_failed = C.Signal(int, str)
    export_progress = C.Signal(str, int, int, int)
    export_done = C.Signal(bool, str)

    def __init__(self, path: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("MultiCam · Inspector")
        self.resize(1180, 700)
        self.data: Inspector | None = None
        self.worker: Thread | None = None
        self._export_cancel: Event | None = None
        self._analysis_thread: Thread | None = None
        self.checks: dict[str, W.QCheckBox] = {}
        self.focused_view: str | None = None
        self.single_mode = False
        self._level_guard = False
        self._session_epoch = 0
        self._render_gen = 0
        self._last_painted_gen = 0

        self._loader = _FrameLoader(self)
        self._loader.frames_ready.connect(self._on_frames_ready)
        self._loader.read_failed.connect(self._on_read_failed)
        self.analysis_ready.connect(self._on_analysis_ready)
        self.analysis_failed.connect(self._on_analysis_failed)
        self.export_progress.connect(self._on_export_progress)
        self.export_done.connect(self._on_export_done)

        page = W.QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        layout = W.QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(10)

        bar = W.QHBoxLayout()
        bar.setSpacing(8)
        layout.addLayout(bar)
        bar.addWidget(button("Open Session", self.choose, object_name="primary"))
        self.btn_analyze = button("Analyze", self.open_analysis)
        self.btn_analyze.setToolTip("Show quick 3D sync, drop, and pacing analysis for the open session")
        self.btn_analyze.setEnabled(False)
        bar.addWidget(self.btn_analyze)
        self.views = W.QHBoxLayout()
        self.views.setSpacing(8)
        bar.addLayout(self.views)
        bar.addStretch()

        self.chk_hist = W.QCheckBox("Histogram")
        self.chk_hist.setChecked(True)
        self.chk_hist.toggled.connect(self._on_hist_toggled)
        bar.addWidget(self.chk_hist)

        self.title = W.QLabel("No session open")
        bar.addWidget(self.title)

        self.gallery = AdaptiveGallery()
        self.gallery.set_show_histogram(True)
        self.gallery.selected.connect(self._on_select)
        self.gallery.enlarged.connect(self._on_enlarge)
        layout.addWidget(self.gallery, 1)

        playback = W.QFrame()
        playback.setObjectName("panel")
        timeline = W.QVBoxLayout(playback)
        timeline.setContentsMargins(12, 10, 12, 10)
        timeline.setSpacing(8)
        layout.addWidget(playback)

        self.slider = JumpSlider(C.Qt.Orientation.Horizontal)
        timeline.addWidget(self.slider)

        controls = W.QHBoxLayout()
        controls.setSpacing(8)
        timeline.addLayout(controls)
        self.play = button("Play", self.toggle_play)
        for widget in (button("‹", lambda: self.step(-1)), self.play, button("›", lambda: self.step(1))):
            controls.addWidget(widget)

        controls.addSpacing(12)
        self.lbl_level_cam = W.QLabel("Levels:")
        self.level_controls = LevelControls(compact=True)
        self.level_controls.levels_changed.connect(self._on_levels_changed)
        self.btn_auto_levels = button("Auto Levels", self._auto_levels_current)
        controls.addWidget(self.lbl_level_cam)
        controls.addWidget(self.level_controls, 1)
        controls.addWidget(self.btn_auto_levels)
        self._set_levels_enabled(False)

        controls.addSpacing(12)
        self.export_button = button("Export Video...", self.choose_export)
        self.export_button.setEnabled(False)
        self.btn_cancel_export = button("Cancel Export", self.cancel_export)
        self.btn_cancel_export.hide()
        controls.addWidget(self.export_button)
        controls.addWidget(self.btn_cancel_export)

        self.export_bar = W.QProgressBar()
        self.export_bar.setRange(0, 100)
        self.export_bar.setTextVisible(True)
        self.export_bar.setFixedHeight(16)
        self.export_bar.hide()
        timeline.addWidget(self.export_bar)

        self.info = W.QLabel("Open a .zarr session directory")
        self.info.setObjectName("status")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.timer = C.QTimer(self)
        self.timer.timeout.connect(lambda: self.step(1))
        self.slider.valueChanged.connect(self.render)

        if path:
            cleaned = str(path).strip().strip('"').strip("'")
            if cleaned and Path(cleaned).exists():
                self.load(cleaned)

    def _set_levels_enabled(self, enabled: bool) -> None:
        self.level_controls.setEnabled(enabled)
        self.btn_auto_levels.setEnabled(enabled)

    def _sync_level_controls(self) -> None:
        if not self.data or not self.focused_view or self.focused_view not in self.data.session.names:
            self.lbl_level_cam.setText("Levels:")
            self._set_levels_enabled(False)
            return
        name = self.focused_view
        grp = self.data.session.cameras[name]
        is_16bit = int(grp.attrs.get("bits", 16)) == 16
        b, w, g = self.data.levels.get(name, (0, 65535, 1.0))
        self._level_guard = True
        try:
            self.lbl_level_cam.setText(f"{name} · {'Mono16' if is_16bit else 'Mono8'}")
            self.level_controls.set_values(b, w, g)
            self._set_levels_enabled(is_16bit)
        finally:
            self._level_guard = False

    def _on_levels_changed(self, black: int, white: int, gamma: float) -> None:
        if self._level_guard or not self.data or not self.focused_view:
            return
        self.data.levels[self.focused_view] = (int(black), int(white), float(gamma))
        self.render()

    def _auto_levels_current(self) -> None:
        if not self.data or not self.focused_view:
            return
        frame = self.data.image(self.focused_view, self.slider.value())
        if frame is None:
            return
        stats = sample_histogram(frame)
        _, _, g = self.data.levels.get(self.focused_view, (0, 65535, 1.0))
        self.level_controls.set_values(stats["auto_black"], stats["auto_white"], g)
        self._on_levels_changed(stats["auto_black"], stats["auto_white"], g)

    def _on_hist_toggled(self, checked: bool) -> None:
        self.gallery.set_show_histogram(checked)
        self.render()

    def _on_select(self, name: str) -> None:
        self.focused_view = name
        self.gallery.set_focused_key(name)
        self._sync_level_controls()

    def _on_enlarge(self, name: str) -> None:
        self.focused_view = name
        self.single_mode = not self.single_mode
        self._sync_level_controls()
        self.render()

    def choose(self) -> None:
        if self.worker and self.worker.is_alive():
            self.statusBar().showMessage("Wait for or cancel the current video export before switching sessions.", 4000)
            return
        if self.data is not None:
            start_dir = str(Path(self.data.session.path).parent)
        else:
            start_dir = str(load_rig_profile().recording.folder or DEFAULT_WORKSPACE_DIR)
        path = W.QFileDialog.getExistingDirectory(self, "Open Session", start_dir)
        if path:
            self.load(path)

    def load(self, path: str | Path) -> None:
        if self.worker and self.worker.is_alive():
            self.statusBar().showMessage("Cannot open a new session while video export is running.", 4000)
            return
        try:
            data = Inspector(path)
        except Exception as exc:
            self.info.setText(str(exc))
            return
        self.timer.stop()
        self.play.setText("Play")
        self._session_epoch += 1
        self._render_gen = 0
        self._last_painted_gen = 0
        self._loader.clear()
        if self.data is not None and hasattr(self.data.session, "close"):
            self.data.session.close()
        self.data = data
        self.btn_analyze.setEnabled(True)
        self.export_button.setEnabled(bool(data.length))
        self.single_mode = False
        self.focused_view = data.session.names[0] if data.session.names else None
        while self.views.count():
            self.views.takeAt(0).widget().deleteLater()
        self.checks.clear()
        for name in data.session.names:
            group = data.session.cameras[name]
            check = W.QCheckBox(name)
            tags = ", ".join(group.attrs.get("tags") or [])
            desc = str(group.attrs.get("description") or "")
            check.setToolTip("\n".join(x for x in (tags, desc) if x))
            check.setChecked(True)
            check.toggled.connect(self.render)
            self.checks[name] = check
            self.views.addWidget(check)

        end = max(1, data.length)
        with C.QSignalBlocker(self.slider):
            self.slider.setRange(0, end - 1)
            self.slider.setValue(0)
        self.timer.setInterval(max(1, round(data.period_ns / 1e6)))
        attrs = data.session.root.attrs
        self.title.setText(
            f"{Path(path).name}  ·  {attrs.get('sync_mode', '?')}  ·  {attrs.get('state', '?')}"
        )
        self.gallery.set_focused_key(self.focused_view)
        self._sync_level_controls()
        self.render()

    def _active_names(self) -> list[str]:
        names = [n for n, box in self.checks.items() if box.isChecked()]
        if self.single_mode and names:
            names = [self.focused_view] if self.focused_view in names else names[:1]
        return names

    def _format_summary(self, tick: int, names: list[str], indices: dict[str, int | None]) -> str:
        assert self.data is not None
        mode_label = "Trigger Aligned" if self.data.verified else "Time Aligned"
        summary = [f"{mode_label}  ·  {self.data.time_seconds(tick):.3f} s  ·  Frame {tick} / {self.data.length}"]
        attrs = self.data.root_attrs
        if attrs.get("reason"):
            summary.append(str(attrs["reason"]))
        for name in names:
            idx = indices.get(name)
            if idx is not None:
                fids = self.data.frame_ids.get(name)
                fid = int(fids[idx]) if (fids is not None and idx < len(fids)) else (idx + 1)
                summary.append(f"{name} #{fid}")
        return "   |   ".join(summary)

    def _prefetch_ahead(self, tick: int, names: list[str]) -> None:
        if not self.data or not self.timer.isActive() or not hasattr(self.data.session, "prefetch"):
            return
        step_ahead = max(
            (self.data.session._chunk_frames.get(n, 4) for n in names),
            default=4,
        )
        for mult in (1, 2):
            next_tick = tick + step_ahead * mult
            if next_tick < self.data.length:
                self.data.session.prefetch([(n, self.data.index_at(n, next_tick)) for n in names])

    def _paint_frames(self, gen: int, tick: int, names: list[str], frames: dict[str, object]) -> None:
        if not self.data:
            return
        self._last_painted_gen = max(self._last_painted_gen, gen)
        dropped = self.data.root_attrs.get("dropped") or {}
        for name in names:
            frame = frames.get(name)
            black, white, gamma = self.data.levels.get(name, (0, 65535, 1.0))
            drop_n = dropped.get(name, 0)
            meta = f"{self.data.session.count(name)} frames" + (f" · drop {drop_n}" if drop_n else "")
            self.gallery.update_tile(
                name,
                frame,
                title=name,
                meta=meta,
                black=black,
                white=white,
                gamma=gamma,
                empty_text="Missing frame",
            )
        if gen == self._render_gen:
            self._prefetch_ahead(tick, names)

    def _on_frames_ready(self, epoch: int, gen: int, tick: int, names: list[str], frames: dict) -> None:
        if epoch != self._session_epoch or self.data is None:
            return
        if gen < self._last_painted_gen:
            return
        current_names = self._active_names()
        if names != current_names and gen != self._render_gen:
            return
        self._paint_frames(gen, tick, names, frames)

    def _on_read_failed(self, epoch: int, gen: int, message: str) -> None:
        if epoch != self._session_epoch:
            return
        if gen == self._render_gen:
            self.timer.stop()
            self.play.setText("Play")
            self.info.setText(f"Read failed: {message}")

    def toggle_play(self) -> None:
        if not self.data or not self.data.length:
            return
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("Play")
        else:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.timer.start()
            self.play.setText("Pause")
            self._prefetch_ahead(self.slider.value(), self._active_names())

    def step(self, delta: int) -> None:
        tick = self.slider.value() + delta
        if tick > self.slider.maximum():
            self.timer.stop()
            self.play.setText("Play")
            return
        self.slider.setValue(max(0, tick))

    def render(self) -> None:
        if not self.data:
            return
        tick = self.slider.value()
        names = self._active_names()
        self.gallery.show_keys(names)
        if self.focused_view:
            self.gallery.set_focused_key(self.focused_view)

        indices = {name: self.data.index_at(name, tick) for name in names}
        self._render_gen += 1
        gen = self._render_gen
        self.info.setText(self._format_summary(tick, names, indices))

        if not names:
            return

        if hasattr(self.data.session, "frames_cached"):
            cached, all_hit = self.data.session.frames_cached([(n, indices[n]) for n in names])
            if all_hit:
                self._loader.clear()
                self._paint_frames(gen, tick, names, cached)
                return

        self._loader.submit(self._session_epoch, gen, self.data, tick, names, indices)

    def open_analysis(self) -> None:
        if not self.data or (self._analysis_thread and self._analysis_thread.is_alive()):
            return
        epoch = self._session_epoch
        data = self.data
        preloaded = {
            "hw_times": data.hw_times,
            "host_times": data.host_times,
            "frame_ids": data.frame_ids,
            "triggers": data.triggers,
        }
        self.btn_analyze.setEnabled(False)
        self.statusBar().showMessage("Analyzing session...")

        def run():
            try:
                report, text = compute_session_analysis(
                    data.session.path,
                    reader=data.session,
                    preloaded=preloaded,
                )
                try:
                    self.analysis_ready.emit(epoch, report, text)
                except RuntimeError:
                    pass
            except Exception as exc:
                try:
                    self.analysis_failed.emit(epoch, str(exc))
                except RuntimeError:
                    pass

        self._analysis_thread = Thread(target=run, name="mc-analyze", daemon=True)
        self._analysis_thread.start()

    def _on_analysis_ready(self, epoch: int, report: dict, text_summary: str) -> None:
        self.btn_analyze.setEnabled(self.data is not None)
        self.statusBar().clearMessage()
        if epoch != self._session_epoch or self.data is None:
            return
        preloaded = {
            "hw_times": self.data.hw_times,
            "host_times": self.data.host_times,
            "frame_ids": self.data.frame_ids,
            "triggers": self.data.triggers,
        }
        dlg = SessionAnalysisDialog(
            self,
            report,
            text_summary,
            session_path=self.data.session.path,
            reader=self.data.session,
            preloaded=preloaded,
        )
        dlg.exec()

    def _on_analysis_failed(self, epoch: int, message: str) -> None:
        self.btn_analyze.setEnabled(self.data is not None)
        if epoch != self._session_epoch:
            return
        self.statusBar().showMessage(f"Analysis failed: {message}", 6000)

    def choose_export(self) -> None:
        if not self.data or not self.data.length or (self.worker and self.worker.is_alive()):
            return
        checked = [n for n, box in self.checks.items() if box.isChecked()]
        dlg = ExportVideoDialog(self, self.data, checked, self.slider.value())
        if dlg.exec() != W.QDialog.DialogCode.Accepted:
            return
        opts = dlg.export_options()
        data = self.data
        cancel_ev = Event()
        self._export_cancel = cancel_ev
        self._export_t0 = time.monotonic()

        def on_progress(label: str, done_frames: int, total_frames: int, active_cams: int) -> None:
            try:
                self.export_progress.emit(label, done_frames, total_frames, active_cams)
            except RuntimeError:
                pass

        def run():
            t0 = time.monotonic()
            try:
                res = data.export(
                    progress_cb=on_progress,
                    cancel_event=cancel_ev,
                    **opts,
                )
                dt = max(0.01, time.monotonic() - t0)
                n_files = len(res["files"])
                n_frames = int(res["frame_count"])
                total_f = n_files * n_frames
                encs = sorted(set((res.get("encoders") or {}).values()))
                enc_txt = f" [{', '.join(encs)}]" if encs else ""
                out_dir = res["out_dir"]
                msg = (
                    f"Exported {n_files} video(s) ({n_frames:,} frames each){enc_txt} "
                    f"in {dt:.1f}s ({total_f / dt:.0f} fps) → {out_dir}"
                )
                ok = True
            except ExportCancelled:
                msg = "Export cancelled (partial files cleaned up)."
                ok = False
            except Exception as exc:
                msg = f"Export failed: {exc}"
                ok = False
            try:
                self.export_done.emit(ok, msg)
            except RuntimeError:
                pass

        self.worker = Thread(target=run, name="mc-export", daemon=True)
        self.worker.start()
        self.export_button.setEnabled(False)
        self.btn_cancel_export.setEnabled(True)
        self.btn_cancel_export.show()
        self.export_bar.setValue(0)
        self.export_bar.setFormat("Starting export...")
        self.export_bar.show()
        self.statusBar().showMessage("Exporting standalone camera videos...")

    def cancel_export(self) -> None:
        if self._export_cancel is not None:
            self._export_cancel.set()
            self.btn_cancel_export.setEnabled(False)
            self.export_bar.setFormat("Cancelling...")
            self.statusBar().showMessage("Cancelling export...")

    def _on_export_progress(
        self, label: str, done_frames: int, total_frames: int, active_cams: int
    ) -> None:
        all_units = max(1, total_frames)
        pct = min(100, int(round(100.0 * done_frames / all_units)))
        elapsed = max(0.05, time.monotonic() - getattr(self, "_export_t0", time.monotonic()))
        fps = done_frames / elapsed
        eta_txt = f" · ETA {_fmt_eta((all_units - done_frames) / fps)}" if fps > 0.5 and done_frames < all_units else ""
        self.export_bar.setValue(pct)
        self.export_bar.setFormat(
            f"{label} · {done_frames:,}/{all_units:,} ({pct}%) · {fps:.0f} fps{eta_txt}"
        )
        self.statusBar().showMessage(
            f"Exporting ({label}) · {done_frames:,}/{all_units:,} frames ({pct}%) · {fps:.0f} fps{eta_txt}"
        )

    def _on_export_done(self, ok: bool, message: str) -> None:
        if self.worker is not None:
            self.worker.join(timeout=0.2)
            self.worker = None
        self._export_cancel = None
        self.export_button.setEnabled(bool(self.data and self.data.length))
        self.btn_cancel_export.hide()
        self.export_bar.hide()
        self.statusBar().showMessage(message, 8000)

    def closeEvent(self, event) -> None:
        if self.worker and self.worker.is_alive():
            event.ignore()
            self.statusBar().showMessage("Video export is still running — cancel it or wait for completion.", 4000)
        else:
            self.timer.stop()
            self._loader.stop()
            if self.data is not None and hasattr(self.data.session, "close"):
                self.data.session.close()
            event.accept()


def run_inspector(*, session: str | Path | None = None, debug: bool = False) -> int:
    DIAG.install_crash_hooks()
    if debug:
        DIAG.set_debug(True)
    app = W.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = W.QApplication(sys.argv[:1])
        style(app)
    window = InspectorWindow(session)
    window.show()
    window.raise_()
    window.activateWindow()
    return app.exec() if owns_app else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="multicam inspector", description="Launch the MultiCam Session Inspector GUI.")
    parser.add_argument("session", nargs="?", help="Optional .zarr session directory to open")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args(argv)
    return run_inspector(session=args.session, debug=args.debug)


if __name__ == "__main__":
    raise SystemExit(main())
