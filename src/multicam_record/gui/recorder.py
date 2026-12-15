import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
from threading import Thread
import time

import numpy as np
from serial.tools import list_ports

from .common import AdaptiveGallery, C, G, LevelControls, W, button, spin, style
from ..camera import CameraPool
from ..config import (
    DEFAULT_RIG_PATH,
    DEFAULT_WORKSPACE_DIR,
    load_rig_profile,
    save_rig_profile,
    workspace_snapshots_dir,
)
from ..diagnostics import DIAG, disk_free_gib
from ..engine import AcquisitionEngine, build_session_path
from ..processing import display_gray8, sample_histogram
from ..schema import (
    MAX_FPS,
    MAX_MARKER_US,
    MIN_FPS,
    MIN_MARKER_US,
    ROI_PRESETS,
    SYNC_MODES,
    CameraConfig,
    auto_exposure_budget_ms,
    centered_roi,
    clamp_fps,
    clamp_gamma,
    clean_view_name,
    compute_shared_auto_exposure_s,
    compute_single_auto_exposure_s,
    ensure_unique_view_names,
    normalize_camera_order_and_names,
    short_model_name,
    shutter_options_for_model,
    validate_hardware_roi,
)
from ..sync import MIN_PHASE_US, Pico, PicoRunner, detect_daisy_chain, detect_pico_gp_slots, period_from_fps


def _set_text(label: W.QLabel, text: str) -> None:
    if label.text() != text:
        label.setText(text)


class AdvancedCameraDialog(W.QDialog):
    """Advanced sensor, timing, and ROI controls."""

    def __init__(
        self,
        parent,
        cfg: CameraConfig,
        active_fps: int,
        sync_mode: str = "daisy_chain",
        all_configs: list[CameraConfig] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"Advanced · {cfg.view_name}")
        self.setMinimumWidth(420)
        self._cfg = cfg
        self._active_fps = clamp_fps(active_fps)
        self._sync_mode = str(sync_mode)
        self._all_configs = list(all_configs) if all_configs else [cfg]
        desc = cfg.capabilities or {}

        layout = W.QVBoxLayout(self)
        form = W.QFormLayout()
        form.setSpacing(10)
        layout.addLayout(form)

        # 1. Exposure Mode (Auto vs Manual)
        self.exp_mode = W.QComboBox()
        self.exp_mode.addItem("Auto", True)
        self.exp_mode.addItem("Manual", False)
        self.exp_mode.setCurrentIndex(0 if cfg.auto_exposure else 1)

        min_e = desc.get("min exposure time", 1e-4) * 1000.0
        max_e = desc.get("max exposure time", 5.0) * 1000.0
        initial_exp = self._auto_exp_preview_ms() if cfg.auto_exposure else cfg.exposure_ms
        self.exposure = spin(min_e, max_e, initial_exp, 3)
        self.exposure.setKeyboardTracking(False)
        self.exposure.setSuffix(" ms")

        min_d = desc.get("min delay time", 0.0) * 1000.0
        max_d = desc.get("max delay time", 5.0) * 1000.0
        self.delay = spin(min_d, max_d, cfg.delay_ms, 3)
        self.delay.setKeyboardTracking(False)
        self.delay.setSuffix(" ms")

        self.exp_mode.currentIndexChanged.connect(self._on_exp_mode_changed)
        self._on_exp_mode_changed()

        form.addRow("Exposure Mode", self.exp_mode)
        form.addRow("Exposure", self.exposure)
        form.addRow("Trigger Delay", self.delay)

        # 2. Shutter & Readout
        self.shutter = W.QComboBox()
        self.shutter.addItems(shutter_options_for_model(cfg.model, cfg.shutter_mode))
        self.shutter.setCurrentText(cfg.shutter_mode)
        form.addRow("Shutter", self.shutter)

        self.pixel_rate = W.QComboBox()
        rates = desc.get("pixelrates") or ([cfg.pixel_rate] if cfg.pixel_rate else [110_000_000])
        for r in rates:
            self.pixel_rate.addItem(f"{r / 1e6:g} MHz", int(r))
        idx = self.pixel_rate.findData(int(cfg.pixel_rate))
        if idx >= 0:
            self.pixel_rate.setCurrentIndex(idx)
        self.pixel_rate.setEnabled(self.pixel_rate.count() > 1)
        form.addRow("Pixel Rate", self.pixel_rate)

        self.noise_filter = W.QComboBox()
        for code, label in (
            ("on", "On"),
            ("on & hot pixel correction", "Hot Pixel Correction"),
            ("off", "Off"),
        ):
            self.noise_filter.addItem(label, code)
        nf_idx = self.noise_filter.findData(cfg.noise_filter)
        if nf_idx >= 0:
            self.noise_filter.setCurrentIndex(nf_idx)
        form.addRow("Noise Filter", self.noise_filter)

        self.bin_mode = W.QComboBox()
        self.bin_mode.addItem("Sum", "sum")
        if desc.get("has average binning"):
            self.bin_mode.addItem("Average", "average")
        bm_idx = self.bin_mode.findData(cfg.binning[2])
        if bm_idx >= 0:
            self.bin_mode.setCurrentIndex(bm_idx)
        self.bin_mode.setEnabled(self.bin_mode.count() > 1)
        form.addRow("Binning Mode", self.bin_mode)

        # 3. Custom ROI
        bx, by, _ = cfg.binning
        max_w = desc.get("max width", 2048) // bx
        max_h = desc.get("max height", 2048) // by
        self._max_h = max_h
        self.lock_sym = W.QCheckBox("Symmetric Vertical ROI")
        self.lock_sym.setChecked(cfg.lock_vertical_symmetry)
        self.roi_x = spin(0, max(0, max_w - 1), cfg.roi[0])
        self.roi_y = spin(0, max(0, max_h - 1), cfg.roi[1])
        self.roi_w = spin(1, max_w, cfg.roi[2])
        self.roi_h = spin(1, max_h, cfg.roi[3])
        for sp in (self.roi_x, self.roi_y, self.roi_w, self.roi_h):
            sp.setKeyboardTracking(False)
        self.roi_h.valueChanged.connect(self._sync_sym_y)
        self.lock_sym.toggled.connect(self._on_sym_toggled)
        self._on_sym_toggled(cfg.lock_vertical_symmetry)

        roi_grid = W.QGridLayout()
        for i, (lbl, sp) in enumerate(
            (("X", self.roi_x), ("Y", self.roi_y), ("W", self.roi_w), ("H", self.roi_h))
        ):
            roi_grid.addWidget(W.QLabel(lbl), i // 2, (i % 2) * 2)
            roi_grid.addWidget(sp, i // 2, (i % 2) * 2 + 1)
        form.addRow("Custom ROI", roi_grid)
        form.addRow("", self.lock_sym)

        # 4. Metadata
        self.tags = W.QLineEdit(", ".join(cfg.tags))
        self.description = W.QLineEdit(cfg.description)
        form.addRow("Tags", self.tags)
        form.addRow("Notes", self.description)

        btns = W.QDialogButtonBox(
            W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel
        )
        btns.accepted.connect(self._validate_and_accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

    def _auto_exp_preview_ms(self) -> float:
        shared_s = compute_shared_auto_exposure_s(self._all_configs, self._sync_mode, self._active_fps)
        if shared_s is not None:
            desc = self._cfg.capabilities or {}
            min_e_s = float(desc.get("min exposure time", 1e-4))
            max_e_s = float(desc.get("max exposure time", 5.0))
            return min(max(shared_s, min_e_s), max_e_s) * 1000.0
        return compute_single_auto_exposure_s(self._cfg, self._sync_mode, self._active_fps) * 1000.0

    def _on_exp_mode_changed(self) -> None:
        is_auto = bool(self.exp_mode.currentData())
        self.exposure.setEnabled(not is_auto)
        self.delay.setEnabled(not is_auto)
        if is_auto:
            self.exposure.setValue(self._auto_exp_preview_ms())
            self.delay.setValue(0.0)

    def _sync_sym_y(self) -> None:
        if self.lock_sym.isChecked():
            self.roi_y.setValue(max(0, (self._max_h - self.roi_h.value()) // 2))

    def _on_sym_toggled(self, checked: bool) -> None:
        self.roi_y.setEnabled(not checked)
        if checked:
            self._sync_sym_y()

    def _validate_and_accept(self) -> None:
        new_roi = (self.roi_x.value(), self.roi_y.value(), self.roi_w.value(), self.roi_h.value())
        bx, by, _ = self._cfg.binning
        new_bin = (bx, by, self.bin_mode.currentData())
        if self._cfg.capabilities:
            try:
                validate_hardware_roi(
                    new_roi,
                    new_bin,
                    self._cfg.capabilities,
                    lock_vertical_symmetry=self.lock_sym.isChecked(),
                )
            except Exception as exc:
                W.QMessageBox.warning(self, "Invalid ROI", str(exc))
                return
        self.accept()

    def updated_fields(self) -> dict:
        new_roi = (self.roi_x.value(), self.roi_y.value(), self.roi_w.value(), self.roi_h.value())
        bx, by, _ = self._cfg.binning
        preset = self._cfg.roi_preset
        if new_roi != self._cfg.roi:
            preset = "custom"
        is_auto = bool(self.exp_mode.currentData())
        return dict(
            auto_exposure=is_auto,
            exposure_ms=self._cfg.exposure_ms if is_auto else self.exposure.value(),
            delay_ms=0.0 if is_auto else self.delay.value(),
            shutter_mode=self.shutter.currentText(),
            pixel_rate=int(self.pixel_rate.currentData()),
            noise_filter=self.noise_filter.currentData(),
            binning=(bx, by, self.bin_mode.currentData()),
            roi=new_roi,
            roi_preset=preset,
            lock_vertical_symmetry=self.lock_sym.isChecked(),
            tags=[t.strip() for t in self.tags.text().split(",") if t.strip()],
            description=self.description.text().strip(),
        )


class RecorderWindow(W.QMainWindow):
    bg_finished = C.Signal(str, object, str)

    def __init__(
        self,
        rig_path: str | None = None,
        *,
        camera_pool: CameraPool | None = None,
        debug_override: bool = False,
        pico_factory=Pico,
    ):
        super().__init__()
        self._pico_factory = pico_factory
        self.setWindowTitle("MultiCam · Recorder")
        self.resize(1220, 820)

        DIAG.install_crash_hooks()
        self.rig_path = Path(rig_path) if rig_path else DEFAULT_RIG_PATH
        self.profile = load_rig_profile(self.rig_path)
        if debug_override:
            self.profile.debug_mode = True
        DIAG.set_debug(self.profile.debug_mode)
        DIAG.set_workspace(self.profile.recording.folder)

        self.pool = camera_pool or CameraPool()
        self.configs: list[CameraConfig] = []

        self.engine: AcquisitionEngine | None = None
        self.pico_runner: PicoRunner | None = None
        self.inspector_windows: list = []
        self.last_session_path: Path | None = None

        self.busy_task = False
        self.pending_record = False
        self._resume_live = False
        self._cursor_busy = False
        self._queued_apply: tuple[list[CameraConfig], str] | None = None
        self._sync_ui_guard = False
        self._roster_guard = False
        self._rate_stamp, self._rate_bytes, self._write_rate = 0.0, 0, 0.0
        self._log_ui_seq = 0
        self._disk_free_gib: float | None = None
        self._next_free_check = 0.0
        self._free_check_busy = False
        self._reported_engine: object | None = None
        self._chain_topology_msg: str = ""
        self._auto_contrast_pending: set[str] = set()

        self._build_ui()
        self.bg_finished.connect(self._on_bg_finished)
        self._load_global_settings_into_ui()
        _set_text(self.status_line, "Select sync mode, then click Scan & Init")

        self.timer = C.QTimer(self, interval=35)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        page = W.QWidget()
        page.setObjectName("page")
        self.setCentralWidget(page)
        root = W.QVBoxLayout(page)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(8)

        # 1. Top Toolbar
        bar = W.QHBoxLayout()
        bar.setSpacing(5)
        root.addLayout(bar)

        self.btn_scan = button("Scan && Init", self.scan_cameras, object_name="primary")
        self.btn_import = button("Import", self.import_profile)
        self.btn_export = button("Export", self.export_profile)
        self.btn_inspector = button("Inspector", self.open_inspector)
        bar.addWidget(self.btn_scan)
        bar.addWidget(self.btn_import)
        bar.addWidget(self.btn_export)
        bar.addWidget(self.btn_inspector)

        bar.addSpacing(4)
        bar.addWidget(W.QLabel("View:"))
        self.view_mode = W.QComboBox()
        self.view_mode.addItem("Grid", "grid")
        self.view_mode.addItem("Single", "single")
        self.view_mode.currentIndexChanged.connect(self._on_view_mode_changed)
        bar.addWidget(self.view_mode)

        self.chk_hist = W.QCheckBox("Histogram")
        self.chk_hist.setChecked(self.profile.show_histogram)
        self.chk_hist.toggled.connect(self._on_hist_toggled)
        bar.addWidget(self.chk_hist)

        bar.addSpacing(4)
        bar.addWidget(W.QLabel("Sync:"))
        self.mode_combo = W.QComboBox()
        for code, label in SYNC_MODES:
            self.mode_combo.addItem(label, code)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        bar.addWidget(self.mode_combo)

        self.lbl_global_fps = W.QLabel("Rate:")
        self.top_fps = spin(MIN_FPS, MAX_FPS, clamp_fps(self.profile.sync.fps))
        self.top_fps.setSuffix(" Hz")
        self.top_fps.setKeyboardTracking(False)
        self.top_fps.valueChanged.connect(self._on_top_fps_changed)
        bar.addWidget(self.lbl_global_fps)
        bar.addWidget(self.top_fps)

        bar.addStretch()
        self.lbl_mode_pill = W.QLabel("")
        self.lbl_mode_pill.setObjectName("modePill")
        self.lbl_mode_pill.setAlignment(C.Qt.AlignmentFlag.AlignCenter)
        self.lbl_mode_pill.setVisible(False)
        self.btn_snapshot = button("Snapshot", self.snapshot_clicked)
        self.btn_snapshot.setEnabled(False)
        self.btn_preview = button("Live", lambda: self.start_session(record=False), object_name="primary")
        self.btn_record = button("Record", self.record_clicked, object_name="record")
        self.btn_stop = button("Stop", self.stop_clicked)
        self.btn_stop.setEnabled(False)
        bar.addWidget(self.lbl_mode_pill)
        bar.addWidget(self.btn_snapshot)
        bar.addWidget(self.btn_preview)
        bar.addWidget(self.btn_record)
        bar.addWidget(self.btn_stop)

        # 2. Adaptive Multi-Camera Gallery
        self.gallery = AdaptiveGallery()
        self.gallery.set_show_histogram(self.profile.show_histogram)
        self.gallery.selected.connect(self._select_camera_by_view)
        self.gallery.enlarged.connect(self._toggle_enlarge_view)
        root.addWidget(self.gallery, 1)

        # 3. Bottom Split (Left Roster + Right Tabs)
        lower = W.QHBoxLayout()
        lower.setSpacing(12)
        root.addLayout(lower)

        roster_col = W.QVBoxLayout()
        roster_col.setSpacing(6)
        lower.addLayout(roster_col, 2)

        roster_hdr = W.QHBoxLayout()
        self.lbl_roster = W.QLabel("Cameras (0/0)")
        self.lbl_roster.setStyleSheet("font-weight: 600;")
        roster_hdr.addWidget(self.lbl_roster)
        roster_hdr.addStretch()
        self.btn_all = button("All", lambda: self._set_all_active(True))
        self.btn_none = button("None", lambda: self._set_all_active(False))
        roster_hdr.addWidget(self.btn_all)
        roster_hdr.addWidget(self.btn_none)
        roster_col.addLayout(roster_hdr)

        self.roster = W.QListWidget()
        self.roster.currentRowChanged.connect(self._on_roster_row_changed)
        self.roster.itemChanged.connect(self._on_roster_item_checked)
        roster_col.addWidget(self.roster, 1)

        self.chain_move_row = W.QHBoxLayout()
        self.btn_up = button("Up", lambda: self._move_chain_item(-1))
        self.btn_down = button("Down", lambda: self._move_chain_item(1))
        self.chain_move_row.addWidget(self.btn_up)
        self.chain_move_row.addWidget(self.btn_down)
        roster_col.addLayout(self.chain_move_row)

        self.tabs = W.QTabWidget()
        lower.addWidget(self.tabs, 5)
        self._build_camera_tab()
        self._build_sync_tab()
        self._build_session_tab()
        self._build_logs_tab()

        # 4. Concise Single-Line Status Bar
        self.status_line = W.QLabel("Ready")
        self.status_line.setObjectName("status")
        self.status_line.setWordWrap(False)
        self.status_line.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
        root.addWidget(self.status_line)

    def _build_camera_tab(self) -> None:
        tab = W.QWidget()
        vbox = W.QVBoxLayout(tab)
        vbox.setContentsMargins(12, 10, 12, 10)
        vbox.setSpacing(8)

        self.cam_banner = W.QLabel("Select a camera")
        self.cam_banner.setStyleSheet("font-weight: 600; color: #164878;")
        self.cam_banner.setWordWrap(True)
        vbox.addWidget(self.cam_banner)

        cols = W.QHBoxLayout()
        cols.setSpacing(12)
        vbox.addLayout(cols)

        # Left: Sensor (Real-Time WYSIWYG)
        grp_acq = W.QGroupBox("Sensor")
        self.form_sensor = W.QFormLayout(grp_acq)
        self.form_sensor.setContentsMargins(12, 16, 12, 10)

        self.ed_view_name = W.QLineEdit()
        self.ed_view_name.editingFinished.connect(self._on_view_name_edited)

        self.lbl_cam_fps = W.QLabel("Target Rate")
        self.sp_cam_fps = spin(MIN_FPS, MAX_FPS, 30)
        self.sp_cam_fps.setSuffix(" Hz")
        self.sp_cam_fps.setKeyboardTracking(False)
        self.sp_cam_fps.valueChanged.connect(self._on_cam_fps_changed)

        self.cb_binning = W.QComboBox()
        for b in (1, 2, 4):
            self.cb_binning.addItem(f"{b} × {b}", b)
        self.cb_binning.currentIndexChanged.connect(self._on_sensor_geometry_changed)

        self.cb_roi_preset = W.QComboBox()
        for key, label in ROI_PRESETS:
            self.cb_roi_preset.addItem(label, key)
        self.cb_roi_preset.currentIndexChanged.connect(self._on_roi_preset_changed)

        self.lbl_roi_actual = W.QLabel("")
        self.lbl_roi_actual.setObjectName("subtle")

        self.form_sensor.addRow("Name", self.ed_view_name)
        self.form_sensor.addRow(self.lbl_cam_fps, self.sp_cam_fps)
        self.form_sensor.addRow("Binning", self.cb_binning)
        self.form_sensor.addRow("ROI", self.cb_roi_preset)
        self.form_sensor.addRow("", self.lbl_roi_actual)
        cols.addWidget(grp_acq, 2)

        # Right: Output & Contrast Sliders
        grp_fmt = W.QGroupBox("Output")
        v_fmt = W.QVBoxLayout(grp_fmt)
        v_fmt.setContentsMargins(12, 16, 12, 10)
        v_fmt.setSpacing(8)

        fmt_top = W.QHBoxLayout()
        fmt_top.addWidget(W.QLabel("Format"))
        self.cb_bits = W.QComboBox()
        self.cb_bits.addItem("Mono16", 16)
        self.cb_bits.addItem("Mono8", 8)
        self.cb_bits.currentIndexChanged.connect(self._on_format_changed)
        fmt_top.addWidget(self.cb_bits, 1)
        self.btn_auto_contrast = button("Auto Levels", self.auto_contrast_current)
        fmt_top.addWidget(self.btn_auto_contrast)
        v_fmt.addLayout(fmt_top)

        self.level_controls = LevelControls(compact=False)
        self.level_controls.levels_changed.connect(self._on_levels_changed)
        v_fmt.addWidget(self.level_controls)

        self.chk_auto_levels_on_live = W.QCheckBox("Auto Levels on Live (all active)")
        self.chk_auto_levels_on_live.setToolTip(
            "Automatically run one-shot Auto Levels (Black/White only; Gamma unchanged) "
            "for all active cameras whenever Live preview starts"
        )
        self.chk_auto_levels_on_live.setChecked(self.profile.auto_levels_on_live)
        self.chk_auto_levels_on_live.toggled.connect(self._on_auto_levels_live_toggled)
        v_fmt.addWidget(self.chk_auto_levels_on_live)
        v_fmt.addStretch()
        cols.addWidget(grp_fmt, 3)

        # Bottom Actions (Clean: Advanced... and Sync Active only)
        act = W.QHBoxLayout()
        self.btn_advanced = button("Advanced...", self.open_advanced_dialog)
        self.btn_sync_all = button("Sync Active", self.sync_to_active_cameras, object_name="primary")
        act.addWidget(self.btn_advanced)
        act.addStretch()
        act.addWidget(self.btn_sync_all)
        vbox.addLayout(act)

        self.tabs.addTab(tab, "Camera")

    def _build_sync_tab(self) -> None:
        tab = W.QWidget()
        vbox = W.QVBoxLayout(tab)
        vbox.setContentsMargins(12, 10, 12, 10)
        self.sync_stack = W.QStackedWidget()
        vbox.addWidget(self.sync_stack)

        # Index 0: Software
        p_sw = W.QWidget()
        l_sw = W.QVBoxLayout(p_sw)
        l_sw.setSpacing(10)
        sw_row = W.QHBoxLayout()
        sw_row.addWidget(W.QLabel("Frame Rate"))
        self.sw_slider = W.QSlider(C.Qt.Orientation.Horizontal)
        self.sw_slider.setRange(MIN_FPS, MAX_FPS)
        self.sw_slider.valueChanged.connect(self.top_fps.setValue)
        sw_row.addWidget(self.sw_slider, 1)
        l_sw.addLayout(sw_row)
        self.lbl_sw_info = W.QLabel("Workstation precision clock · concurrent USB software trigger")
        self.lbl_sw_info.setObjectName("chain")
        l_sw.addWidget(self.lbl_sw_info)
        l_sw.addStretch()
        self.sync_stack.addWidget(p_sw)

        # Index 1: Daisy Chain
        p_dc = W.QWidget()
        l_dc = W.QVBoxLayout(p_dc)
        l_dc.setSpacing(10)
        dc_top = W.QHBoxLayout()
        self.btn_detect_chain = button("Detect Chain", self.auto_detect_daisy_chain, object_name="primary")
        dc_top.addWidget(self.btn_detect_chain)
        dc_top.addWidget(W.QLabel("SMA #4 Status Expos ──► SMA #1 Exp Trig In"))
        dc_top.addStretch()
        l_dc.addLayout(dc_top)

        self.lbl_chain_map = W.QLabel("")
        self.lbl_chain_map.setObjectName("chain")
        self.lbl_chain_map.setWordWrap(True)
        l_dc.addWidget(self.lbl_chain_map)

        dc_rate = W.QHBoxLayout()
        dc_rate.addWidget(W.QLabel("Frame Rate"))
        self.dc_slider = W.QSlider(C.Qt.Orientation.Horizontal)
        self.dc_slider.setRange(MIN_FPS, MAX_FPS)
        self.dc_slider.valueChanged.connect(self.top_fps.setValue)
        dc_rate.addWidget(self.dc_slider, 1)
        l_dc.addLayout(dc_rate)
        l_dc.addStretch()
        self.sync_stack.addWidget(p_dc)

        # Index 2: External (Pico)
        p_pico = W.QWidget()
        l_pico = W.QHBoxLayout(p_pico)
        l_pico.setSpacing(8)
        g_p1 = W.QGroupBox("External Trigger")
        f_p1 = W.QFormLayout(g_p1)
        f_p1.setHorizontalSpacing(8)
        self.cb_port = W.QComboBox()
        self.cb_port.setEditable(True)
        self.cb_port.editTextChanged.connect(self._on_pico_params_changed)
        self.btn_ports = button("Refresh", self.refresh_serial_ports)
        port_row = W.QHBoxLayout()
        port_row.addWidget(self.cb_port, 1)
        port_row.addWidget(self.btn_ports)
        self.sp_pulse_us = spin(MIN_PHASE_US, 100_000, self.profile.sync.pulse_us)
        self.sp_pulse_us.setKeyboardTracking(False)
        self.sp_pulse_us.setSuffix(" µs")
        self.sp_pulse_us.valueChanged.connect(self._on_pico_params_changed)

        self.gpio_checks = []
        gpio_row = W.QHBoxLayout()
        for idx in range(1, 6):
            chk = W.QCheckBox(f"GP{idx}")
            chk.toggled.connect(self._on_pico_params_changed)
            self.gpio_checks.append(chk)
            gpio_row.addWidget(chk)

        marker_row = W.QHBoxLayout()
        self.chk_marker = W.QCheckBox("Start / End")
        self.chk_marker.setChecked(self.profile.sync.marker_enabled)
        self.chk_marker.toggled.connect(self._on_pico_params_changed)
        self.sp_marker_us = spin(MIN_MARKER_US, MAX_MARKER_US, self.profile.sync.marker_pulse_us)
        self.sp_marker_us.setKeyboardTracking(False)
        self.sp_marker_us.setSingleStep(500)
        self.sp_marker_us.setSuffix(" µs")
        self.sp_marker_us.valueChanged.connect(self._on_pico_params_changed)
        self.btn_marker_test = button("Test GP6", self.test_pico_marker)
        marker_row.addWidget(self.chk_marker)
        marker_row.addWidget(self.sp_marker_us, 1)
        marker_row.addWidget(self.btn_marker_test)

        pico_btns = W.QHBoxLayout()
        self.btn_pico_test = button("Start Pulses", self.start_pico_standalone)
        self.btn_pico_stop = button("Stop Pulses", lambda: self.stop_pico_standalone(False))
        pico_btns.addWidget(self.btn_pico_test)
        pico_btns.addWidget(self.btn_pico_stop)

        self.lbl_pico_state = W.QLabel("Idle")
        self.lbl_pico_state.setObjectName("subtle")
        self.lbl_pico_state.setWordWrap(True)

        f_p1.addRow("Port", port_row)
        f_p1.addRow("Pulse Width", self.sp_pulse_us)
        f_p1.addRow("Camera GPIO", gpio_row)
        f_p1.addRow("GP6 Marker", marker_row)
        f_p1.addRow("Bench Output", pico_btns)
        f_p1.addRow("", self.lbl_pico_state)

        g_p2 = W.QGroupBox("Camera Binding")
        f_p2 = W.QFormLayout(g_p2)
        f_p2.setHorizontalSpacing(8)
        self.sp_gpio_slot = spin(0, 5, 0)
        self.sp_gpio_slot.setSpecialValueText("Unassigned")
        self.sp_gpio_slot.valueChanged.connect(self._on_gpio_slot_changed)
        gp_btns = W.QHBoxLayout()
        self.btn_detect_gpio = button("Detect GP", self.detect_pico_slots, object_name="primary")
        self.btn_auto_gpio = button("Auto GP1–GP5", self.auto_assign_pico_slots)
        gp_btns.addWidget(self.btn_detect_gpio)
        gp_btns.addWidget(self.btn_auto_gpio)
        self.lbl_pico_bindings = W.QLabel("")
        self.lbl_pico_bindings.setWordWrap(True)
        self.lbl_pico_bindings.setObjectName("subtle")
        f_p2.addRow("GPIO Slot", self.sp_gpio_slot)
        f_p2.addRow("", gp_btns)
        f_p2.addRow("", self.lbl_pico_bindings)

        l_pico.addWidget(g_p1, 3)
        l_pico.addWidget(g_p2, 2)
        self.sync_stack.addWidget(p_pico)

        # Index 3: Independent
        p_ind = W.QWidget()
        l_ind = W.QVBoxLayout(p_ind)
        self.lbl_ind_summary = W.QLabel("")
        self.lbl_ind_summary.setObjectName("chain")
        self.lbl_ind_summary.setWordWrap(True)
        l_ind.addWidget(self.lbl_ind_summary)
        l_ind.addStretch()
        self.sync_stack.addWidget(p_ind)
        self._sync_pages = {
            "daisy_chain": p_dc,
            "software": p_sw,
            "pico": p_pico,
            "independent": p_ind,
        }

        self.tabs.addTab(tab, "Sync")

    def _build_session_tab(self) -> None:
        tab = W.QWidget()
        hbox = W.QHBoxLayout(tab)
        hbox.setContentsMargins(12, 10, 12, 10)
        hbox.setSpacing(12)

        grp_out = W.QGroupBox("Destination")
        f_out = W.QFormLayout(grp_out)
        f_out.setContentsMargins(12, 16, 12, 10)

        self.ed_folder = W.QLineEdit(self.profile.recording.folder)
        self.ed_folder.editingFinished.connect(self._save_recording_settings)
        folder_row = W.QHBoxLayout()
        folder_row.addWidget(self.ed_folder, 1)
        folder_row.addWidget(button("Browse", self._browse_folder))

        self.ed_snap_folder = W.QLineEdit(self.profile.recording.snapshot_folder)
        self.ed_snap_folder.editingFinished.connect(self._save_recording_settings)
        snap_row = W.QHBoxLayout()
        snap_row.addWidget(self.ed_snap_folder, 1)
        snap_row.addWidget(button("Browse", self._browse_snap_folder))

        self.ed_prefix = W.QLineEdit(self.profile.recording.prefix)
        self.ed_prefix.setPlaceholderText("Optional session prefix")
        self.ed_prefix.textChanged.connect(self._save_recording_settings)

        self.lbl_next_path = W.QLabel("")
        self.lbl_next_path.setObjectName("subtle")
        self.lbl_next_path.setWordWrap(True)

        f_out.addRow("Directory", folder_row)
        f_out.addRow("Snapshots", snap_row)
        f_out.addRow("Prefix", self.ed_prefix)
        f_out.addRow("Next File", self.lbl_next_path)
        hbox.addWidget(grp_out, 3)

        grp_buf = W.QGroupBox("Acquisition")
        f_buf = W.QFormLayout(grp_buf)
        f_buf.setContentsMargins(12, 16, 12, 10)

        self.sp_seconds = spin(0.0, 86400.0, self.profile.recording.seconds, 1)
        self.sp_seconds.setSpecialValueText("Continuous")
        self.sp_seconds.setSuffix(" s")
        self.sp_seconds.valueChanged.connect(self._save_recording_settings)

        self.sp_buffer = spin(0.1, 256.0, self.profile.recording.buffer_gib, 1)
        self.sp_buffer.setSuffix(" GiB")
        self.sp_buffer.valueChanged.connect(self._save_recording_settings)

        self.chk_compress = W.QCheckBox("Zstd Compression")
        self.chk_compress.setChecked(self.profile.recording.compression)
        self.chk_compress.toggled.connect(self._save_recording_settings)

        self.lbl_budget = W.QLabel("")
        self.lbl_budget.setObjectName("subtle")
        self.lbl_budget.setWordWrap(True)

        f_buf.addRow("Duration", self.sp_seconds)
        f_buf.addRow("RAM Buffer", self.sp_buffer)
        f_buf.addRow("", self.chk_compress)
        f_buf.addRow("", self.lbl_budget)
        hbox.addWidget(grp_buf, 2)

        self.tabs.addTab(tab, "Session")

    def _build_logs_tab(self) -> None:
        tab = W.QWidget()
        hbox = W.QHBoxLayout(tab)
        hbox.setContentsMargins(12, 10, 12, 10)
        hbox.setSpacing(12)

        # Left: Fixed-in-place Live Telemetry (never scrolls)
        grp_tel = W.QGroupBox("Live Telemetry")
        v_tel = W.QVBoxLayout(grp_tel)
        v_tel.setContentsMargins(12, 16, 12, 10)
        v_tel.setSpacing(6)

        self.lbl_tel_session = W.QLabel("State: Idle")
        self.lbl_tel_session.setObjectName("telemetryBox")
        self.lbl_tel_io = W.QLabel("RAM Buffer: 0 / 0 MiB  ·  Disk: 0.0 MiB/s")
        self.lbl_tel_io.setObjectName("telemetryBox")
        self.lbl_tel_cams = W.QLabel("No active cameras")
        self.lbl_tel_cams.setObjectName("telemetryBox")
        self.lbl_tel_logpath = W.QLabel("")
        self.lbl_tel_logpath.setObjectName("subtle")
        self.lbl_tel_logpath.setWordWrap(True)

        v_tel.addWidget(self.lbl_tel_session)
        v_tel.addWidget(self.lbl_tel_io)
        v_tel.addWidget(self.lbl_tel_cams)
        v_tel.addStretch()
        v_tel.addWidget(self.lbl_tel_logpath)

        ctrl_row = W.QHBoxLayout()
        ctrl_row.setSpacing(8)
        self.chk_debug = W.QCheckBox("Debug Mode")
        self.chk_debug.setChecked(self.profile.debug_mode)
        self.chk_debug.toggled.connect(self._on_debug_toggled)
        self.btn_clear_log = button("Clear", self.clear_event_log)
        self.btn_export_diag = button("Export Bundle", self.export_diagnostics, object_name="primary")
        ctrl_row.addWidget(self.chk_debug)
        ctrl_row.addStretch()
        ctrl_row.addWidget(self.btn_clear_log)
        ctrl_row.addWidget(self.btn_export_diag)
        v_tel.addLayout(ctrl_row)

        # Right: Chronological Scrolling Event Log
        grp_ev = W.QGroupBox("Event Log")
        v_ev = W.QVBoxLayout(grp_ev)
        v_ev.setContentsMargins(10, 14, 10, 10)
        self.log_view = W.QPlainTextEdit()
        self.log_view.setObjectName("eventLog")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setLineWrapMode(W.QPlainTextEdit.LineWrapMode.NoWrap)
        v_ev.addWidget(self.log_view, 1)

        hbox.addWidget(grp_tel, 2)
        hbox.addWidget(grp_ev, 3)
        self.tabs.addTab(tab, "Logs")

    # ------------------------------------------------------------------
    # State & Persistence Helpers
    # ------------------------------------------------------------------

    @property
    def current_mode(self) -> str:
        return str(self.mode_combo.currentData())

    @property
    def current_cfg(self) -> CameraConfig | None:
        row = self.roster.currentRow()
        return self.configs[row] if 0 <= row < len(self.configs) else None

    @property
    def is_recording(self) -> bool:
        return bool(self.engine and self.engine.active and not self.engine.preview)

    def active_configs(self) -> list[CameraConfig]:
        return [c for c in self.configs if c.active]

    def _persist(self) -> None:
        old_folder = self.profile.recording.folder
        new_folder = self.ed_folder.text().strip()
        if new_folder and new_folder != old_folder:
            DIAG.set_workspace(new_folder)
            self._next_free_check = 0.0

        self.profile.show_histogram = self.chk_hist.isChecked()
        self.profile.layout_mode = str(self.view_mode.currentData())
        self.profile.debug_mode = self.chk_debug.isChecked()
        self.profile.auto_levels_on_live = self.chk_auto_levels_on_live.isChecked()
        self.profile.sync.mode = self.current_mode
        self.profile.sync.fps = clamp_fps(self.top_fps.value())
        self.profile.sync.pico_port = self.cb_port.currentText().strip()
        self.profile.sync.pulse_us = int(self.sp_pulse_us.value())
        self.profile.sync.pico_channels = [
            i for i, chk in enumerate(self.gpio_checks, start=1) if chk.isChecked()
        ] or [1]
        self.profile.sync.marker_enabled = self.chk_marker.isChecked()
        self.profile.sync.marker_pulse_us = int(self.sp_marker_us.value())
        self.profile.recording.folder = new_folder
        self.profile.recording.snapshot_folder = self.ed_snap_folder.text().strip()
        self.profile.recording.prefix = self.ed_prefix.text().strip()
        self.profile.recording.seconds = float(self.sp_seconds.value())
        self.profile.recording.buffer_gib = float(self.sp_buffer.value())
        self.profile.recording.compression = self.chk_compress.isChecked()
        self.profile.update_from_cameras(self.configs)
        try:
            save_rig_profile(self.profile, self.rig_path)
        except Exception:
            pass

    def _load_global_settings_into_ui(self) -> None:
        self._sync_ui_guard = True
        try:
            m_idx = self.mode_combo.findData(self.profile.sync.mode)
            if m_idx >= 0:
                self.mode_combo.setCurrentIndex(m_idx)
            v_idx = self.view_mode.findData(self.profile.layout_mode)
            if v_idx >= 0:
                self.view_mode.setCurrentIndex(v_idx)
            self.chk_hist.setChecked(self.profile.show_histogram)
            self.gallery.set_show_histogram(self.profile.show_histogram)
            self.chk_debug.setChecked(self.profile.debug_mode)
            self.chk_auto_levels_on_live.setChecked(self.profile.auto_levels_on_live)
            fps = clamp_fps(self.profile.sync.fps)
            self.top_fps.setValue(fps)
            self._sync_sliders_to_fps(fps)
            self.refresh_serial_ports()
            if self.profile.sync.pico_port:
                self.cb_port.setCurrentText(self.profile.sync.pico_port)
            self.sp_pulse_us.setValue(self.profile.sync.pulse_us)
            wanted = set(self.profile.sync.pico_channels)
            for idx, chk in enumerate(self.gpio_checks, start=1):
                chk.setChecked(idx in wanted)
            self.chk_marker.setChecked(self.profile.sync.marker_enabled)
            self.sp_marker_us.setValue(self.profile.sync.marker_pulse_us)
            self.ed_folder.setText(self.profile.recording.folder)
            self.ed_snap_folder.setText(self.profile.recording.snapshot_folder)
            self.ed_prefix.setText(self.profile.recording.prefix)
            self.sp_seconds.setValue(self.profile.recording.seconds)
            self.sp_buffer.setValue(self.profile.recording.buffer_gib)
            self.chk_compress.setChecked(self.profile.recording.compression)
            if self.current_mode in self._sync_pages:
                self.sync_stack.setCurrentWidget(self._sync_pages[self.current_mode])
        finally:
            self._sync_ui_guard = False
        self._refresh_mode_visibility()

    def refresh_serial_ports(self) -> None:
        ports = [p.device for p in list_ports.comports()]
        cur = self.cb_port.currentText().strip()
        with C.QSignalBlocker(self.cb_port):
            self.cb_port.clear()
            self.cb_port.addItems(ports)
            if cur:
                self.cb_port.setCurrentText(cur)
            elif ports:
                self.cb_port.setCurrentIndex(0)

    # ------------------------------------------------------------------
    # Camera Discovery & Roster Management
    # ------------------------------------------------------------------

    def _sync_configs_to_pool(self, configs: list[CameraConfig]) -> list[CameraConfig]:
        out = normalize_camera_order_and_names(configs, sync_mode=self.current_mode)
        for cfg in out:
            if cfg.serial in self.pool.handles:
                self.pool.handles[cfg.serial].config = cfg
        return out

    def _sync_gpio_checks_from_slots(self, configs: list[CameraConfig]) -> None:
        assigned = {c.gpio_slot for c in configs if c.active and c.gpio_slot in range(1, 6)}
        if not assigned:
            return
        for idx, chk in enumerate(self.gpio_checks, start=1):
            with C.QSignalBlocker(chk):
                chk.setChecked(idx in assigned)

    def scan_cameras(self) -> None:
        if self.busy_task or (self.engine and self.engine.active):
            return
        self.refresh_serial_ports()
        self.busy_task = True
        mode = self.current_mode
        fps = clamp_fps(self.top_fps.value())
        pico_port = self.cb_port.currentText().strip()
        pulse_us = int(self.sp_pulse_us.value())
        pico_factory = self._pico_factory
        _set_text(self.status_line, f"Scanning & initializing ({self.mode_combo.currentText()})...")
        W.QApplication.processEvents()

        def worker():
            try:
                found = self.pool.scan(self.profile, sync_mode=mode, configure_new=False)
                chain_info = None
                pico_probe_msg = ""
                if found:
                    if mode == "daisy_chain" and len(found) >= 2:
                        try:
                            handles = self.pool.get_handles(found)
                            ordered, groups, msg = detect_daisy_chain(handles)
                            rank = {ser: i for i, ser in enumerate(ordered, start=1)}
                            found.sort(key=lambda c: rank.get(c.serial, 9999))
                            for idx, cfg in enumerate(found, start=1):
                                updated = replace(cfg, chain_order=idx)
                                found[idx - 1] = updated
                            found = normalize_camera_order_and_names(found, sync_mode=mode)
                            for cfg in found:
                                if cfg.serial in self.pool.handles:
                                    self.pool.handles[cfg.serial].config = cfg
                            chain_info = (ordered, groups, msg)
                        except Exception as probe_exc:
                            DIAG.warn("sync", f"Auto daisy-chain probe skipped on scan: {probe_exc}")
                    elif mode == "pico" and pico_port:
                        try:
                            handles = self.pool.get_handles(found)
                            slot_map, pico_probe_msg = detect_pico_gp_slots(
                                handles,
                                pico_port,
                                pulse_us=pulse_us,
                                pico_factory=pico_factory,
                            )
                            if any(v in range(1, 6) for v in slot_map.values()):
                                found = [
                                    replace(c, gpio_slot=slot_map.get(c.serial, 0))
                                    for c in found
                                ]
                                found = normalize_camera_order_and_names(found, sync_mode="pico")
                                for cfg in found:
                                    if cfg.serial in self.pool.handles:
                                        self.pool.handles[cfg.serial].config = cfg
                        except Exception as probe_exc:
                            DIAG.warn("pico", f"Auto Pico GP probe skipped on scan: {probe_exc}")
                    before_serials = [c.serial for c in found]
                    found = self.pool.apply_configs(found, sync_mode=mode, global_fps=fps, skip_failed=True)
                    kept_serials = {c.serial for c in found}
                    skipped = [ser for ser in before_serials if ser not in kept_serials]
                    found = normalize_camera_order_and_names(found, sync_mode=mode)
                    for cfg in found:
                        if cfg.serial in self.pool.handles:
                            self.pool.handles[cfg.serial].config = cfg
                    if skipped:
                        skip_note = f"skipped unresponsive: {', '.join(skipped)}"
                        pico_probe_msg = f"{pico_probe_msg} · {skip_note}" if pico_probe_msg else skip_note
                self.bg_finished.emit("scan", (found, chain_info, pico_probe_msg), "")
            except Exception as exc:
                self.bg_finished.emit("scan", ([], None, ""), str(exc))

        Thread(target=worker, daemon=True).start()

    def _rebuild_roster(self, keep_serial: str | None = None) -> None:
        self._roster_guard = True
        try:
            self.roster.clear()
            mode = self.current_mode
            for idx, cfg in enumerate(self.configs, start=1):
                short_m = short_model_name(cfg.model)
                if mode == "daisy_chain":
                    prefix = f"#{idx} "
                elif mode == "pico" and cfg.gpio_slot:
                    prefix = f"[GP{cfg.gpio_slot}] "
                else:
                    prefix = ""
                item = W.QListWidgetItem(f"{prefix}{cfg.view_name}  ·  {short_m}  ·  {cfg.serial}")
                item.setData(C.Qt.ItemDataRole.UserRole, cfg.serial)
                item.setCheckState(
                    C.Qt.CheckState.Checked if cfg.active else C.Qt.CheckState.Unchecked
                )
                self.roster.addItem(item)
            target_row = next(
                (i for i, c in enumerate(self.configs) if c.serial == keep_serial),
                0 if self.configs else -1,
            )
            self.roster.setCurrentRow(target_row)
        finally:
            self._roster_guard = False
        self._load_camera_into_form(self.current_cfg)
        self._update_summaries()

    def _on_roster_row_changed(self, row: int) -> None:
        if self._roster_guard:
            return
        cfg = self.current_cfg
        self._load_camera_into_form(cfg)
        self.gallery.set_focused_key(cfg.view_name if cfg else None)

    def _on_roster_item_checked(self, item: W.QListWidgetItem) -> None:
        if self._roster_guard or self.is_recording:
            return
        serial = item.data(C.Qt.ItemDataRole.UserRole)
        checked = item.checkState() == C.Qt.CheckState.Checked
        for idx, cfg in enumerate(self.configs):
            if cfg.serial == serial:
                self.configs[idx] = replace(cfg, active=checked)
                if serial in self.pool.handles:
                    self.pool.handles[serial].config = self.configs[idx]
                break
        self._persist()
        self._update_summaries()
        active = self.active_configs()
        if self.engine and self.engine.active and self.engine.preview:
            if active:
                self._apply_hardware_live_or_idle(active, "Updating active cameras...")
            else:
                self.stop_clicked()
        elif active and self.current_mode != "independent" and any(c.auto_exposure for c in active):
            self._apply_hardware_live_or_idle(active, "Aligning active camera exposure...")

    def _set_all_active(self, active: bool) -> None:
        if self.is_recording:
            return
        for i, cfg in enumerate(self.configs):
            self.configs[i] = replace(cfg, active=active)
            if cfg.serial in self.pool.handles:
                self.pool.handles[cfg.serial].config = self.configs[i]
        self._rebuild_roster(self.current_cfg.serial if self.current_cfg else None)
        self._persist()
        if self.engine and self.engine.active and self.engine.preview and not active:
            self.stop_clicked()
        elif active and self.current_mode != "independent" and any(c.auto_exposure for c in self.configs):
            self._apply_hardware_live_or_idle(self.active_configs(), "Aligning active camera exposure...")

    def _move_chain_item(self, delta: int) -> None:
        if self.is_recording or self.busy_task:
            return
        row = self.roster.currentRow()
        new_row = row + delta
        if not (0 <= row < len(self.configs) and 0 <= new_row < len(self.configs)):
            return
        self.configs[row], self.configs[new_row] = self.configs[new_row], self.configs[row]
        for idx, cfg in enumerate(self.configs, start=1):
            self.configs[idx - 1] = replace(cfg, chain_order=idx)
            if cfg.serial in self.pool.handles:
                self.pool.handles[cfg.serial].config = self.configs[idx - 1]
        self._chain_topology_msg = ""
        self._rebuild_roster(self.configs[new_row].serial)
        self._persist()
        if self.current_mode == "daisy_chain" and (row == 0 or new_row == 0):
            active = self.active_configs()
            if active:
                self._apply_hardware_live_or_idle(active, "Updating Daisy Chain master...")

    # ------------------------------------------------------------------
    # Real-Time WYSIWYG Camera Parameter Updates
    # ------------------------------------------------------------------

    def _load_camera_into_form(self, cfg: CameraConfig | None) -> None:
        self._sync_ui_guard = True
        try:
            if cfg is None:
                _set_text(self.cam_banner, "No cameras detected")
                return
            self.ed_view_name.setText(cfg.view_name)
            self.sp_cam_fps.setValue(clamp_fps(cfg.target_fps))

            b_idx = self.cb_binning.findData(cfg.binning[0])
            if b_idx >= 0:
                self.cb_binning.setCurrentIndex(b_idx)
            p_idx = self.cb_roi_preset.findData(cfg.roi_preset)
            if p_idx >= 0:
                self.cb_roi_preset.setCurrentIndex(p_idx)

            self.cb_bits.setCurrentIndex(self.cb_bits.findData(cfg.bits))
            self.level_controls.set_values(cfg.black, cfg.white, cfg.gamma)
            self.sp_gpio_slot.setValue(cfg.gpio_slot)
            self._update_camera_banner(cfg)
        finally:
            self._sync_ui_guard = False
        self._refresh_mode_visibility()

    def _update_camera_banner(self, d: CameraConfig) -> None:
        fps_txt = f"Max {d.estimated_fps:.1f} FPS" if d.estimated_fps else "Max N/A"
        gain_txt = f"{d.conversion_factor:g} e⁻/DN" if d.conversion_factor else "N/A"
        exp_mode = "Auto" if d.auto_exposure else "Manual"
        exp_val = d.effective_exposure_ms if d.auto_exposure else d.exposure_ms
        x, y, w, h = d.roi
        _set_text(
            self.lbl_roi_actual,
            f"{w} × {h} at ({x}, {y})  ·  {d.shutter_mode}  ·  {d.pixel_rate/1e6:g} MHz",
        )
        _set_text(
            self.cam_banner,
            f"{d.view_name}  ·  {short_model_name(d.model)}  ·  SN {d.serial}  ·  "
            f"Exposure {exp_val:.2f} ms ({exp_mode})  ·  {fps_txt}  ·  {gain_txt}",
        )

    def _update_cfg_in_memory(self, updated: CameraConfig) -> None:
        for i, c in enumerate(self.configs):
            if c.serial == updated.serial:
                self.configs[i] = updated
                break
        if updated.serial in self.pool.handles:
            self.pool.handles[updated.serial].config = updated

    def _on_view_name_edited(self) -> None:
        if self._sync_ui_guard or self.is_recording or self.current_cfg is None:
            return
        cfg = self.current_cfg
        old_name = cfg.view_name
        wanted = clean_view_name(self.ed_view_name.text(), old_name)
        if wanted == old_name:
            return
        idx = self.roster.currentRow()
        self.configs[idx] = replace(cfg, view_name=wanted)
        self.configs = ensure_unique_view_names(self.configs)
        final_cfg = self.configs[idx]
        if cfg.serial in self.pool.handles:
            self.pool.handles[cfg.serial].config = final_cfg
        if self.engine and self.engine.preview and old_name in self.engine.latest:
            self.engine.latest[final_cfg.view_name] = self.engine.latest.pop(old_name)
        self._rebuild_roster(cfg.serial)
        self._persist()

    def _on_format_changed(self) -> None:
        if self._sync_ui_guard or self.is_recording or self.current_cfg is None:
            return
        updated = replace(self.current_cfg, bits=int(self.cb_bits.currentData()))
        self._update_cfg_in_memory(updated)
        self._persist()
        self._update_summaries()

    def _on_levels_changed(self, black: int, white: int, gamma: float) -> None:
        if self._sync_ui_guard or self.current_cfg is None:
            return
        updated = replace(
            self.current_cfg,
            black=int(black),
            white=int(white),
            gamma=clamp_gamma(gamma),
        )
        self._update_cfg_in_memory(updated)
        self._persist()

    def _on_cam_fps_changed(self) -> None:
        if self._sync_ui_guard or self.is_recording or self.current_cfg is None:
            return
        cfg = self.current_cfg
        hz = clamp_fps(self.sp_cam_fps.value())
        if hz == cfg.target_fps:
            return
        target = replace(cfg, target_fps=hz)
        self._apply_hardware_live_or_idle([target], f"Updating {target.view_name} to {hz} Hz...")

    def _on_sensor_geometry_changed(self) -> None:
        if self._sync_ui_guard or self.is_recording or self.current_cfg is None:
            return
        cfg = self.current_cfg
        b = int(self.cb_binning.currentData())
        binning = (b, b, cfg.binning[2])
        preset = str(self.cb_roi_preset.currentData())
        if preset == "custom":
            preset = "1024x1024"
            with C.QSignalBlocker(self.cb_roi_preset):
                self.cb_roi_preset.setCurrentIndex(0)
        desc = cfg.capabilities or {"max width": 2048, "max height": 2048}
        roi = centered_roi(desc["max width"], desc["max height"], binning, preset, desc)
        target = replace(cfg, binning=binning, roi_preset=preset, roi=roi)
        self._apply_hardware_live_or_idle([target], f"Applying {b}×{b} binning · {target.view_name}...")

    def _on_roi_preset_changed(self) -> None:
        if self._sync_ui_guard or self.is_recording or self.current_cfg is None:
            return
        cfg = self.current_cfg
        preset = str(self.cb_roi_preset.currentData())
        if preset == "custom":
            self.open_advanced_dialog()
            return
        desc = cfg.capabilities or {"max width": 2048, "max height": 2048}
        roi = centered_roi(desc["max width"], desc["max height"], cfg.binning, preset, desc)
        target = replace(cfg, roi_preset=preset, roi=roi)
        self._apply_hardware_live_or_idle([target], f"Applying ROI {preset} · {target.view_name}...")

    def auto_contrast_current(self) -> None:
        cfg = self.current_cfg
        if cfg is None:
            return
        frame = self.engine.latest.get(cfg.view_name) if self.engine else None
        if frame is None:
            self.statusBar().showMessage("Start Live preview before running Auto Levels", 4000)
            return
        stats = sample_histogram(frame)
        self.level_controls.set_values(stats["auto_black"], stats["auto_white"], cfg.gamma)
        self._on_levels_changed(stats["auto_black"], stats["auto_white"], cfg.gamma)

    def open_advanced_dialog(self) -> None:
        if self.is_recording or self.busy_task or self.current_cfg is None:
            return
        cfg = self.current_cfg
        eff_fps = cfg.target_fps if self.current_mode == "independent" else self.top_fps.value()
        dlg = AdvancedCameraDialog(
            self, cfg, eff_fps, sync_mode=self.current_mode, all_configs=self.configs
        )
        if dlg.exec() == W.QDialog.DialogCode.Accepted:
            changes = dlg.updated_fields()
            target = replace(cfg, **changes)
            self._apply_hardware_live_or_idle([target], f"Applying advanced settings · {target.view_name}...")
        else:
            self._load_camera_into_form(cfg)

    def sync_to_active_cameras(self) -> None:
        if self.is_recording or self.busy_task or self.current_cfg is None:
            return
        src = self.current_cfg
        targets = []
        for c in self.configs:
            if not c.active and c.serial != src.serial:
                continue
            desc = c.capabilities or {"max width": 2048, "max height": 2048}
            bmode = src.binning[2]
            if bmode == "average" and not desc.get("has average binning"):
                bmode = "sum"
            binning = (src.binning[0], src.binning[1], bmode)
            if src.roi_preset != "custom":
                roi = centered_roi(desc["max width"], desc["max height"], binning, src.roi_preset, desc)
                preset = src.roi_preset
            else:
                bw = desc["max width"] // binning[0]
                bh = desc["max height"] // binning[1]
                w = min(bw, src.roi[2])
                h = min(bh, src.roi[3])
                roi = ((bw - w) // 2, (bh - h) // 2, w, h)
                preset = "custom"
            shutter = (
                src.shutter_mode
                if src.shutter_mode in shutter_options_for_model(c.model, c.shutter_mode)
                else c.shutter_mode
            )
            merged = replace(
                c,
                target_fps=src.target_fps,
                binning=binning,
                roi_preset=preset,
                roi=roi,
                bits=src.bits,
                black=src.black,
                white=src.white,
                gamma=src.gamma,
                auto_exposure=src.auto_exposure,
                exposure_ms=src.exposure_ms,
                delay_ms=src.delay_ms,
                noise_filter=src.noise_filter,
                shutter_mode=shutter,
            )
            targets.append(merged)
        if targets:
            self._apply_hardware_live_or_idle(targets, f"Syncing {len(targets)} cameras...")

    def _apply_hardware_live_or_idle(self, targets: list[CameraConfig], message: str) -> None:
        if self.is_recording:
            return
        if self.busy_task:
            self._queued_apply = (targets, message)
            return
        was_live = bool(self.engine and self.engine.active and self.engine.preview)
        eng_to_stop = self.engine if was_live else None
        if eng_to_stop is not None:
            eng_to_stop.stop()
        self._resume_live = self._resume_live or was_live
        self.busy_task = True
        _set_text(self.status_line, message)
        mode = self.current_mode
        fps = clamp_fps(self.top_fps.value())

        def worker():
            try:
                if eng_to_stop is not None and eng_to_stop.thread is not None:
                    eng_to_stop.thread.join(timeout=8.0)
                    eng_to_stop.thread = None
                applied = self.pool.apply_configs(targets, sync_mode=mode, global_fps=fps)
                self.bg_finished.emit("apply", applied, "")
            except Exception as exc:
                self.bg_finished.emit("apply", [], str(exc))

        Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Sync Modes, Auto-Detect Daisy-Chain & Rig Import/Export
    # ------------------------------------------------------------------

    def _sync_sliders_to_fps(self, fps: int) -> None:
        hz = clamp_fps(fps)
        for sl in (self.sw_slider, self.dc_slider):
            with C.QSignalBlocker(sl):
                sl.setValue(hz)
        max_high = max(MIN_PHASE_US, period_from_fps(hz) - MIN_PHASE_US)
        with C.QSignalBlocker(self.sp_pulse_us):
            self.sp_pulse_us.setMaximum(max_high)
            if self.sp_pulse_us.value() > max_high:
                self.sp_pulse_us.setValue(max_high)

    def _refresh_mode_visibility(self) -> None:
        mode = self.current_mode
        is_ind = mode == "independent"
        self.lbl_global_fps.setVisible(not is_ind)
        self.top_fps.setVisible(not is_ind)
        self.btn_up.setVisible(mode == "daisy_chain")
        self.btn_down.setVisible(mode == "daisy_chain")
        self.lbl_cam_fps.setVisible(is_ind)
        self.sp_cam_fps.setVisible(is_ind)
        self.sp_cam_fps.setEnabled(bool(is_ind and self.current_cfg is not None and not self.is_recording))

    def _on_mode_changed(self) -> None:
        if self._sync_ui_guard or self.is_recording:
            return
        if self.current_mode in self._sync_pages:
            self.sync_stack.setCurrentWidget(self._sync_pages[self.current_mode])
        self._refresh_mode_visibility()
        if self.configs:
            self.configs = self._sync_configs_to_pool(self.configs)
        self._rebuild_roster(self.current_cfg.serial if self.current_cfg else None)
        self._persist()
        targets = self.active_configs()
        if self.current_mode == "daisy_chain" and len(self.configs) >= 2:
            self.auto_detect_daisy_chain(interactive=False)
        elif self.current_mode == "pico" and self.configs and self.cb_port.currentText().strip():
            self.detect_pico_slots(interactive=False)
        elif targets:
            self._apply_hardware_live_or_idle(targets, f"Switching to {self.mode_combo.currentText()}...")

    def _on_top_fps_changed(self, value: int) -> None:
        if self._sync_ui_guard:
            return
        hz = clamp_fps(value)
        self._sync_ui_guard = True
        try:
            self._sync_sliders_to_fps(hz)
        finally:
            self._sync_ui_guard = False

        self._persist()
        self._update_summaries()

        auto_targets = [c for c in self.active_configs() if c.auto_exposure]
        if self.is_recording:
            try:
                self.engine.update_sync(
                    fps=hz,
                    pulse_us=self.sp_pulse_us.value(),
                    channels=self.profile.sync.pico_channels,
                )
            except Exception as exc:
                self.statusBar().showMessage(str(exc), 5000)
        elif self.engine and self.engine.active and self.engine.preview:
            if auto_targets:
                self._apply_hardware_live_or_idle(auto_targets, f"Updating rate & exposure to {hz} Hz...")
            else:
                self.engine.update_sync(
                    fps=hz,
                    pulse_us=self.sp_pulse_us.value(),
                    channels=self.profile.sync.pico_channels,
                )
        elif self.pico_runner and self.pico_runner.active:
            try:
                self.pico_runner.update(fps=hz, pulse_us=self.sp_pulse_us.value())
            except Exception as exc:
                self.statusBar().showMessage(str(exc), 5000)
        elif auto_targets:
            self._apply_hardware_live_or_idle(auto_targets, f"Updating exposure for {hz} Hz...")

    def _on_pico_params_changed(self) -> None:
        if self._sync_ui_guard:
            return
        channels = [i for i, chk in enumerate(self.gpio_checks, start=1) if chk.isChecked()]
        if self.engine and self.engine.active and self.current_mode == "pico" and channels:
            try:
                self.engine.update_sync(
                    fps=self.top_fps.value(),
                    pulse_us=self.sp_pulse_us.value(),
                    channels=channels,
                )
            except Exception as exc:
                self.statusBar().showMessage(str(exc), 5000)
        elif self.pico_runner and self.pico_runner.active and channels:
            try:
                self.pico_runner.update(
                    fps=self.top_fps.value(),
                    pulse_us=self.sp_pulse_us.value(),
                    slots=channels,
                )
            except Exception as exc:
                self.statusBar().showMessage(str(exc), 5000)
        self._persist()
        self._update_summaries()

    def _on_gpio_slot_changed(self, slot: int) -> None:
        if self._sync_ui_guard or self.current_cfg is None:
            return
        serial = self.current_cfg.serial
        for i, c in enumerate(self.configs):
            if c.serial == serial:
                self.configs[i] = replace(c, gpio_slot=int(slot))
                break
        if slot in range(1, 6):
            with C.QSignalBlocker(self.gpio_checks[slot - 1]):
                self.gpio_checks[slot - 1].setChecked(True)
        self.configs = self._sync_configs_to_pool(self.configs)
        self._rebuild_roster(serial)
        self._persist()

    def detect_pico_slots(self, _checked: bool = False, *, interactive: bool = True) -> None:
        if self.busy_task or self.is_recording or not self.configs:
            return
        if self.pico_runner and self.pico_runner.active:
            if interactive:
                self.statusBar().showMessage("Stop bench pulses before probing GP1–GP5", 4000)
            return
        port = self.cb_port.currentText().strip()
        if not port:
            if interactive:
                self.statusBar().showMessage("Select a Pico serial port first", 4000)
            return
        was_live = bool(self.engine and self.engine.active and self.engine.preview)
        eng_to_stop = self.engine if was_live else None
        if eng_to_stop is not None:
            eng_to_stop.stop()
        self._resume_live = self._resume_live or was_live
        snapshot = list(self.configs)
        handles = self.pool.get_handles(snapshot)
        mode = self.current_mode
        fps = clamp_fps(self.top_fps.value())
        pulse_us = int(self.sp_pulse_us.value())
        pico_factory = self._pico_factory
        self.busy_task = True
        _set_text(
            self.status_line,
            "Probing Pico GP1–GP5..." if interactive else "Switching to External & probing Pico GP1–GP5...",
        )

        def worker():
            try:
                if eng_to_stop is not None and eng_to_stop.thread is not None:
                    eng_to_stop.thread.join(timeout=8.0)
                    eng_to_stop.thread = None
                slot_map, msg = detect_pico_gp_slots(
                    handles,
                    port,
                    pulse_us=pulse_us,
                    pico_factory=pico_factory,
                )
                reordered = list(snapshot)
                if any(v in range(1, 6) for v in slot_map.values()):
                    reordered = [replace(c, gpio_slot=slot_map.get(c.serial, 0)) for c in reordered]
                reordered = normalize_camera_order_and_names(reordered, sync_mode="pico")
                for cfg in reordered:
                    if cfg.serial in self.pool.handles:
                        self.pool.handles[cfg.serial].config = cfg
                active = [c for c in reordered if c.active]
                applied = (
                    self.pool.apply_configs(active, sync_mode=mode, global_fps=fps)
                    if active
                    else []
                )
                self.bg_finished.emit("pico_gp", (slot_map, msg, applied, interactive), "")
            except Exception as exc:
                self.bg_finished.emit("pico_gp", interactive, str(exc))

        Thread(target=worker, daemon=True).start()

    def auto_detect_daisy_chain(self, _checked: bool = False, *, interactive: bool = True) -> None:
        if self.busy_task or self.is_recording or not self.configs:
            return
        was_live = bool(self.engine and self.engine.active and self.engine.preview)
        eng_to_stop = self.engine if was_live else None
        if eng_to_stop is not None:
            eng_to_stop.stop()
        self._resume_live = self._resume_live or was_live
        snapshot = list(self.configs)
        handles = self.pool.get_handles(snapshot)
        mode = self.current_mode
        fps = clamp_fps(self.top_fps.value())
        self.busy_task = True
        _set_text(
            self.status_line,
            "Probing SMA daisy chain..." if interactive else "Switching to Daisy Chain & probing SMA topology...",
        )

        def worker():
            try:
                if eng_to_stop is not None and eng_to_stop.thread is not None:
                    eng_to_stop.thread.join(timeout=8.0)
                    eng_to_stop.thread = None
                ordered, groups, msg = detect_daisy_chain(handles)
                rank = {ser: i for i, ser in enumerate(ordered, start=1)}
                reordered = sorted(snapshot, key=lambda c: rank.get(c.serial, 9999))
                for idx, cfg in enumerate(reordered, start=1):
                    updated = replace(cfg, chain_order=idx)
                    reordered[idx - 1] = updated
                    if cfg.serial in self.pool.handles:
                        self.pool.handles[cfg.serial].config = updated
                active = [c for c in reordered if c.active]
                applied = (
                    self.pool.apply_configs(active, sync_mode=mode, global_fps=fps)
                    if active
                    else []
                )
                self.bg_finished.emit("chain", (ordered, groups, msg, applied, interactive), "")
            except Exception as exc:
                self.bg_finished.emit("chain", interactive, str(exc))

        Thread(target=worker, daemon=True).start()

    def start_pico_standalone(self) -> None:
        if self.pico_runner and self.pico_runner.active:
            return
        if self.engine and self.engine.active and self.current_mode == "pico":
            return
        port = self.cb_port.currentText().strip()
        slots = [i for i, chk in enumerate(self.gpio_checks, start=1) if chk.isChecked()] or [1]
        try:
            self.pico_runner = PicoRunner(
                port, fps=self.top_fps.value(), pulse_us=self.sp_pulse_us.value(), slots=slots
            )
        except Exception as exc:
            _set_text(self.status_line, str(exc))

    def stop_pico_standalone(self, wait: bool = False) -> None:
        if self.pico_runner:
            self.pico_runner.stop(wait=wait)
            if wait:
                self.pico_runner = None

    def test_pico_marker(self) -> None:
        if self.busy_task or (self.engine and self.engine.active):
            return
        if self.pico_runner and self.pico_runner.active:
            self.statusBar().showMessage("Stop bench pulses before testing GP6 marker", 4000)
            return
        port = self.cb_port.currentText().strip()
        if not port:
            self.statusBar().showMessage("Select a Pico serial port first", 4000)
            return
        pulse_us = int(self.sp_marker_us.value())
        self.busy_task = True
        _set_text(self.status_line, f"Sending GP6 test marker ({pulse_us} µs)...")

        def worker():
            pico = None
            try:
                pico = Pico(port)
                pico.ensure_idle()
                emitted = pico.pulse_marker(pulse_us)
                dbg = pico.debug_info()
                self.bg_finished.emit("marker", (emitted, dbg), "")
            except Exception as exc:
                self.bg_finished.emit("marker", None, str(exc))
            finally:
                if pico is not None:
                    try:
                        pico.close()
                    except Exception:
                        pass

        Thread(target=worker, daemon=True).start()

    def auto_assign_pico_slots(self) -> None:
        if self.is_recording or not self.configs:
            return
        slot = 1
        assigned = []
        for idx, cfg in enumerate(self.configs):
            if cfg.active and slot <= 5:
                self.configs[idx] = replace(cfg, gpio_slot=slot)
                if cfg.serial in self.pool.handles:
                    self.pool.handles[cfg.serial].config = self.configs[idx]
                assigned.append(slot)
                slot += 1
            elif not cfg.active:
                self.configs[idx] = replace(cfg, gpio_slot=0)
                if cfg.serial in self.pool.handles:
                    self.pool.handles[cfg.serial].config = self.configs[idx]
        self.configs = self._sync_configs_to_pool(self.configs)
        with C.QSignalBlocker(self):
            for idx, chk in enumerate(self.gpio_checks, start=1):
                with C.QSignalBlocker(chk):
                    chk.setChecked(idx in assigned)
        self._rebuild_roster(self.current_cfg.serial if self.current_cfg else None)
        self._persist()
        DIAG.info(
            "pico",
            "Auto-assigned camera GPIO slots",
            bindings={c.view_name: f"GP{c.gpio_slot}" for c in self.configs if c.gpio_slot in range(1, 6)},
        )

    def import_profile(self) -> None:
        if self.busy_task or self.is_recording:
            return
        path, _ = W.QFileDialog.getOpenFileName(
            self, "Import Rig Profile", str(self.rig_path.parent), "TOML (*.toml)"
        )
        if not path:
            return
        try:
            self.profile = load_rig_profile(path)
            DIAG.set_debug(self.profile.debug_mode)
            DIAG.set_workspace(self.profile.recording.folder)
            self._next_free_check = 0.0
            self._load_global_settings_into_ui()
            DIAG.info("ui", f"Imported rig profile from {path}")
            if self.configs:
                merged = [
                    self.profile.apply_to_camera(c, idx)
                    for idx, c in enumerate(self.configs, start=1)
                ]
                merged = ensure_unique_view_names(merged)
                merged.sort(key=lambda c: (c.chain_order if c.chain_order > 0 else 9999, c.serial))
                for idx, c in enumerate(merged, start=1):
                    merged[idx - 1] = replace(c, chain_order=idx)
                self._apply_hardware_live_or_idle(merged, f"Applying profile {Path(path).name}...")
            else:
                self._persist()
                _set_text(self.status_line, f"Imported {Path(path).name}")
        except Exception as exc:
            DIAG.error("ui", f"Profile import failed: {exc}")
            W.QMessageBox.warning(self, "Import Failed", str(exc))

    def open_inspector(self) -> None:
        from .inspector import InspectorWindow

        target = self.last_session_path
        if target is None or not target.exists():
            folder = Path(self.ed_folder.text().strip() or str(DEFAULT_WORKSPACE_DIR))
            if folder.exists():
                zarrs = sorted(folder.glob("*.zarr"), key=lambda p: p.stat().st_mtime, reverse=True)
                if zarrs:
                    target = zarrs[0]
        win = InspectorWindow(target)
        self.inspector_windows.append(win)
        win.show()
        win.raise_()
        win.activateWindow()

    def export_profile(self) -> None:
        self._persist()
        path, _ = W.QFileDialog.getSaveFileName(
            self, "Export Rig Profile", str(self.rig_path), "TOML (*.toml)"
        )
        if not path:
            return
        if not path.lower().endswith(".toml"):
            path += ".toml"
        try:
            save_rig_profile(self.profile, path)
            DIAG.info("ui", f"Exported rig profile to {path}")
            _set_text(self.status_line, f"Exported {Path(path).name}")
        except Exception as exc:
            DIAG.error("ui", f"Profile export failed: {exc}")
            W.QMessageBox.warning(self, "Export Failed", str(exc))

    # ------------------------------------------------------------------
    # Preview & Recording Session Control
    # ------------------------------------------------------------------

    def _browse_folder(self) -> None:
        chosen = W.QFileDialog.getExistingDirectory(self, "Output Directory", self.ed_folder.text())
        if chosen:
            self.ed_folder.setText(chosen)
            self._save_recording_settings()

    def _browse_snap_folder(self) -> None:
        chosen = W.QFileDialog.getExistingDirectory(self, "Snapshot Directory", self.ed_snap_folder.text())
        if chosen:
            self.ed_snap_folder.setText(chosen)
            self._save_recording_settings()

    def _set_busy_cursor(self, busy: bool) -> None:
        if bool(busy) == self._cursor_busy:
            return
        self._cursor_busy = bool(busy)
        if busy:
            self.setCursor(C.Qt.CursorShape.BusyCursor)
        else:
            self.unsetCursor()

    def _set_mode_pill(self, state: str, text: str) -> None:
        if state == "idle" or not text:
            if self.lbl_mode_pill.isVisible():
                self.lbl_mode_pill.setVisible(False)
            return
        if self.lbl_mode_pill.property("runState") != state:
            self.lbl_mode_pill.setProperty("runState", state)
            self.lbl_mode_pill.style().unpolish(self.lbl_mode_pill)
            self.lbl_mode_pill.style().polish(self.lbl_mode_pill)
        _set_text(self.lbl_mode_pill, text)
        if not self.lbl_mode_pill.isVisible():
            self.lbl_mode_pill.setVisible(True)

    def snapshot_clicked(self) -> None:
        eng = self.engine
        if not (eng and eng.active and eng.preview):
            return
        out_dir = Path(
            self.ed_snap_folder.text().strip()
            or workspace_snapshots_dir(self.ed_folder.text().strip())
        )
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            DIAG.error("ui", f"Snapshot directory failed: {exc}")
            W.QMessageBox.warning(self, "Snapshot Failed", str(exc))
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        saved_files = []
        for idx, c in enumerate(self.configs, start=1):
            if not c.active:
                continue
            pixels = eng.latest.get(c.view_name)
            if pixels is None:
                continue
            img8 = np.ascontiguousarray(display_gray8(pixels, c.black, c.white, c.gamma))
            h, w = img8.shape
            qimg = G.QImage(img8.data, w, h, img8.strides[0], G.QImage.Format.Format_Grayscale8)
            fname = f"cam{idx}_{stamp}.jpg"
            if qimg.save(str(out_dir / fname), "JPG", 95):
                saved_files.append(fname)

        if saved_files:
            DIAG.info("snapshot", f"Saved {len(saved_files)} snapshot(s)", folder=str(out_dir), files=saved_files)
            msg = f"Saved {len(saved_files)} snapshot(s) to {out_dir}"
            self.statusBar().showMessage(msg, 5000)
        else:
            self.statusBar().showMessage("Waiting for first live frame before snapshot", 3000)

    def _save_recording_settings(self) -> None:
        if self._sync_ui_guard:
            return
        old_folder = self.profile.recording.folder
        new_folder = self.ed_folder.text().strip()
        if new_folder and new_folder != old_folder:
            cur_snap = self.ed_snap_folder.text().strip()
            if not cur_snap or cur_snap == str(workspace_snapshots_dir(old_folder)):
                with C.QSignalBlocker(self.ed_snap_folder):
                    self.ed_snap_folder.setText(str(workspace_snapshots_dir(new_folder)))
        self._persist()
        self._update_summaries()

    def _on_debug_toggled(self, checked: bool) -> None:
        if self._sync_ui_guard:
            return
        DIAG.set_debug(checked)
        self._persist()

    def clear_event_log(self) -> None:
        self._log_ui_seq = DIAG.clear_ui_lines()
        self.log_view.clear()

    def export_diagnostics(self) -> None:
        self._persist()
        ws = self.ed_folder.text().strip() or str(DEFAULT_WORKSPACE_DIR)
        try:
            bundle = DIAG.export_bundle(ws, self.rig_path)
            _set_text(self.status_line, f"Exported bundle  ·  {bundle.name}")
            self.statusBar().showMessage(f"Diagnostic bundle saved to {bundle}", 6000)
        except Exception as exc:
            DIAG.error("ui", f"Diagnostic bundle export failed: {exc}")
            W.QMessageBox.warning(self, "Export Failed", str(exc))

    def _on_view_mode_changed(self) -> None:
        if not self._sync_ui_guard:
            self._persist()

    def _on_hist_toggled(self, checked: bool) -> None:
        self.gallery.set_show_histogram(checked)
        if not self._sync_ui_guard:
            self._persist()

    def _on_auto_levels_live_toggled(self, _checked: bool) -> None:
        if not self._sync_ui_guard:
            self._persist()

    def _select_camera_by_view(self, view_name: str) -> None:
        for i, c in enumerate(self.configs):
            if c.view_name == view_name:
                self.roster.setCurrentRow(i)
                self.gallery.set_focused_key(view_name)
                return

    def _toggle_enlarge_view(self, view_name: str) -> None:
        self._select_camera_by_view(view_name)
        next_idx = 0 if self.view_mode.currentData() == "single" else 1
        self.view_mode.setCurrentIndex(next_idx)

    def _check_chain_continuity(self, active: list[CameraConfig]) -> bool:
        if self.current_mode != "daisy_chain" or len(active) <= 1:
            return True
        active_indices = [i for i, c in enumerate(self.configs) if c.active]
        expected_span = list(range(active_indices[0], active_indices[-1] + 1))
        if active_indices != expected_span or active_indices[0] != 0:
            missing = [
                self.configs[i].view_name
                for i in range(0, active_indices[-1] + 1)
                if not self.configs[i].active
            ]
            ans = W.QMessageBox.question(
                self,
                "Daisy Chain Warning",
                f"Upstream chain nodes ({', '.join(missing)}) are inactive.\n"
                "Downstream cameras will not receive hardware triggers through inactive nodes.\nContinue anyway?",
            )
            return ans == W.QMessageBox.StandardButton.Yes
        return True

    def start_session(self, record: bool) -> None:
        if self.busy_task or (self.engine and self.engine.active):
            return
        active = self.active_configs()
        if not active:
            self.statusBar().showMessage("Select at least one active camera", 5000)
            return
        if not self._check_chain_continuity(active):
            return
        self._persist()

        if self.current_mode == "pico" and self.pico_runner and self.pico_runner.active:
            self.stop_pico_standalone(wait=True)

        try:
            handles = self.pool.get_handles(active)
            rec_cfg = self.profile.recording if record else None
            self.engine = AcquisitionEngine(
                handles,
                self.profile.sync,
                rec_cfg,
                pico_factory=self._pico_factory,
            )
            self._auto_contrast_pending = (
                set()
                if (record or not self.chk_auto_levels_on_live.isChecked())
                else {c.serial for c in active}
            )
            self._rate_stamp, self._rate_bytes, self._write_rate = time.monotonic(), 0, 0.0
            if record:
                self.btn_record.setText("Starting...")
                self._set_mode_pill("busy", "STARTING REC...")
                _set_text(self.status_line, "Preparing cameras for recording...")
            else:
                self.btn_preview.setText("Starting...")
                self._set_mode_pill("busy", "STARTING LIVE...")
                _set_text(self.status_line, "Preparing cameras for live preview...")
            self.btn_preview.setEnabled(False)
            self.btn_record.setEnabled(False)
            self.btn_stop.setEnabled(True)
            self._set_busy_cursor(True)
            W.QApplication.processEvents()
            self.engine.start()
            self._tick()
        except Exception as exc:
            self._set_busy_cursor(False)
            self._set_mode_pill("idle", "")
            self.btn_preview.setText("Live")
            self.btn_record.setText("Record")
            _set_text(self.status_line, f"Start failed: {exc}")
            self.statusBar().showMessage(str(exc), 6000)

    def record_clicked(self) -> None:
        if self.engine and self.engine.active and self.engine.preview:
            if not self.ed_folder.text().strip():
                self.statusBar().showMessage("Select an output directory in Session", 5000)
                return
            self.pending_record = True
            self.btn_record.setText("Starting...")
            self.btn_record.setEnabled(False)
            self.btn_preview.setEnabled(False)
            self.btn_snapshot.setEnabled(False)
            self._set_mode_pill("busy", "STARTING REC...")
            self._set_busy_cursor(True)
            _set_text(self.status_line, "Switching from Live to Recording...")
            W.QApplication.processEvents()
            self.engine.stop()
        else:
            self.start_session(record=True)

    def stop_clicked(self) -> None:
        self.pending_record = False
        self._resume_live = False
        self._auto_contrast_pending.clear()
        if self.engine and self.engine.active:
            self.btn_stop.setText("Stopping...")
            self.btn_stop.setEnabled(False)
            self.btn_snapshot.setEnabled(False)
            self._set_mode_pill("busy", "STOPPING...")
            self._set_busy_cursor(True)
            _set_text(self.status_line, "Stopping...")
            W.QApplication.processEvents()
            self.engine.stop()
        elif self.pico_runner and self.pico_runner.active:
            self.stop_pico_standalone(wait=False)

    # ------------------------------------------------------------------
    # Background Completion & Periodic UI Tick
    # ------------------------------------------------------------------

    def _on_bg_finished(self, kind: str, payload: object, error: str) -> None:
        self.busy_task = False
        if kind == "scan":
            if isinstance(payload, tuple) and len(payload) == 3:
                found_list, chain_info, pico_probe_msg = payload
            elif isinstance(payload, tuple):
                found_list, chain_info = payload
                pico_probe_msg = ""
            else:
                found_list, chain_info, pico_probe_msg = payload, None, ""
            self.configs = self._sync_configs_to_pool(list(found_list or []))
            self._chain_topology_msg = chain_info[2] if chain_info is not None else ""
            if self.current_mode == "pico":
                self._sync_gpio_checks_from_slots(self.configs)
            self._rebuild_roster()
            self._persist()
            if error:
                DIAG.error("scan", f"Camera scan failed: {error}")
                _set_text(self.status_line, f"Scan error: {error}")
            else:
                DIAG.info(
                    "scan",
                    f"{len(self.configs)} camera(s) online",
                    cameras=[f"{c.view_name}({short_model_name(c.model)}:{c.serial})" for c in self.configs],
                )
                if chain_info is not None:
                    ordered, groups, msg = chain_info
                    DIAG.info("sync", f"Daisy chain auto-detected on scan: {msg}", ordered=ordered, groups=len(groups))
                    _set_text(self.status_line, f"{len(self.configs)} camera(s) online · {msg}")
                elif pico_probe_msg:
                    DIAG.info("pico", f"Pico GP auto-detected on scan: {pico_probe_msg}")
                    _set_text(self.status_line, f"{len(self.configs)} camera(s) online · {pico_probe_msg}")
                else:
                    _set_text(self.status_line, f"{len(self.configs)} camera(s) online")
            return

        if kind == "apply":
            if not error and payload:
                by_serial = {c.serial: c for c in payload}
                for i, c in enumerate(self.configs):
                    if c.serial in by_serial:
                        self.configs[i] = by_serial[c.serial]
                self._rebuild_roster(self.current_cfg.serial if self.current_cfg else None)
                self._persist()
                _set_text(self.status_line, f"Updated {len(by_serial)} camera(s)")
            else:
                DIAG.error("camera", f"Hardware update failed: {error}")
                _set_text(self.status_line, f"Update failed: {error}")
        elif kind == "marker":
            if not error and payload is not None:
                emitted, dbg = payload
                fw = dbg.get("firmware", "MULTICAM6")
                _set_text(self.status_line, f"GP6 marker sent ({emitted} µs · {fw})")
                _set_text(self.lbl_pico_state, f"Idle · GP6 test marker sent ({emitted} µs · {fw})")
            else:
                _set_text(self.status_line, f"GP6 marker failed: {error}")
                _set_text(self.lbl_pico_state, f"Error: {error}")
        elif kind == "pico_gp":
            if not error and isinstance(payload, tuple):
                slot_map, msg, applied, interactive = payload
                applied_by_ser = {c.serial: c for c in (applied or [])}
                has_any = any(v in range(1, 6) for v in slot_map.values())
                updated_list = []
                for c in self.configs:
                    base = applied_by_ser.get(c.serial, c)
                    if has_any:
                        base = replace(base, gpio_slot=slot_map.get(c.serial, 0))
                    updated_list.append(base)
                self.configs = self._sync_configs_to_pool(updated_list)
                self._sync_gpio_checks_from_slots(self.configs)
                self._rebuild_roster(self.current_cfg.serial if self.current_cfg else None)
                self._persist()
                DIAG.info(
                    "pico",
                    f"Pico GP {'detected' if interactive else 'auto-detected'}: {msg}",
                    bindings={c.view_name: f"GP{c.gpio_slot}" for c in self.configs if c.gpio_slot in range(1, 6)},
                )
                _set_text(self.status_line, msg)
                missing = [c.serial for c in self.configs if slot_map.get(c.serial, 0) == 0]
                if interactive and missing:
                    W.QMessageBox.information(self, "Pico GP Binding", msg)
            else:
                interactive = bool(payload) if isinstance(payload, bool) else True
                DIAG.error("pico", f"Pico GP probe failed: {error}")
                _set_text(self.status_line, f"GP probe failed: {error}")
                if interactive:
                    W.QMessageBox.warning(self, "Pico GP Probe Failed", error)
        elif kind == "chain":
            if not error and isinstance(payload, tuple):
                ordered, chains, msg, applied, interactive = payload
                rank = {ser: i for i, ser in enumerate(ordered, start=1)}
                applied_by_ser = {c.serial: c for c in (applied or [])}
                self.configs.sort(key=lambda c: rank.get(c.serial, 9999))
                updated_list = []
                for idx, c in enumerate(self.configs, start=1):
                    base = applied_by_ser.get(c.serial, c)
                    updated_list.append(replace(base, chain_order=idx))
                self.configs = self._sync_configs_to_pool(updated_list)
                self._chain_topology_msg = msg
                self._rebuild_roster(self.current_cfg.serial if self.current_cfg else None)
                self._persist()
                DIAG.info(
                    "sync",
                    f"Daisy chain {'detected' if interactive else 'auto-detected'}: {msg}",
                    ordered=ordered,
                    groups=len(chains),
                )
                _set_text(self.status_line, msg)
                if interactive and len(chains) > 1:
                    W.QMessageBox.information(self, "Daisy Chain Topology", msg)
            else:
                interactive = bool(payload) if isinstance(payload, bool) else True
                DIAG.error("sync", f"Daisy chain probe failed: {error}")
                _set_text(self.status_line, f"Chain probe failed: {error}")
                if interactive:
                    W.QMessageBox.warning(self, "Chain Probe Failed", error)

        if self._queued_apply is not None:
            queued_targets, queued_msg = self._queued_apply
            self._queued_apply = None
            self._apply_hardware_live_or_idle(queued_targets, queued_msg)
            return

        if self._resume_live:
            self._resume_live = False
            if not error and self.active_configs():
                self.start_session(record=False)

    def _update_summaries(self) -> None:
        active = self.active_configs()
        _set_text(self.lbl_roster, f"Cameras ({len(active)}/{len(self.configs)})")

        if active:
            ind_parts = [
                f"{c.view_name}: {c.target_fps} Hz · {c.effective_exposure_ms:.2f} ms"
                for c in active
            ]
            _set_text(self.lbl_ind_summary, "   |   ".join(ind_parts))
        else:
            _set_text(self.lbl_ind_summary, "No active cameras")

        if self.configs:
            if self._chain_topology_msg:
                _set_text(self.lbl_chain_map, self._chain_topology_msg)
            else:
                nodes = []
                for idx, c in enumerate(self.configs, start=1):
                    state = "" if c.active else " [off]"
                    nodes.append(f"#{idx} {c.view_name}{state}")
                _set_text(self.lbl_chain_map, "  ──►  ".join(nodes))
        else:
            _set_text(self.lbl_chain_map, "No cameras detected")

        bound = [f"GP{c.gpio_slot} ← {c.view_name}" for c in active if c.gpio_slot in range(1, 6)]
        if self.chk_marker.isChecked():
            bound.append(f"GP6 → EEG/EMG ({self.sp_marker_us.value()} µs Start/End)")
        _set_text(self.lbl_pico_bindings, ", ".join(bound) if bound else "No GPIO bindings")

        sample_path = build_session_path(
            self.ed_folder.text().strip() or str(DEFAULT_WORKSPACE_DIR),
            self.ed_prefix.text().strip(),
            check_exists=False,
        )
        _set_text(self.lbl_next_path, str(sample_path))

        fps = clamp_fps(self.top_fps.value())
        disk_per_s = sum(
            c.roi[2]
            * c.roi[3]
            * (1 if c.bits == 8 else 2)
            * (c.target_fps if self.current_mode == "independent" else fps)
            for c in active
        )
        buf_s = (self.sp_buffer.value() * 2**30 / disk_per_s) if disk_per_s > 0 else 0.0
        warn = ""
        if self.current_mode != "independent" and active:
            ceilings = [c.estimated_fps for c in active if c.estimated_fps]
            if ceilings and fps > min(ceilings) + 0.5:
                warn = f"\nRate {fps} Hz exceeds camera ceiling ({min(ceilings):.1f} FPS)"
        _set_text(
            self.lbl_budget,
            f"Throughput ≈ {disk_per_s / 2**20:.1f} MiB/s  ·  Buffer ≈ {buf_s:.1f} s{warn}",
        )

    def _tick(self) -> None:
        eng = self.engine
        running = bool(eng and eng.active)
        if eng and not running and eng.thread is not None:
            eng.thread.join(timeout=1.0)
            eng.thread = None
            if eng.path and eng.path.exists():
                self.last_session_path = eng.path
            if self.pending_record:
                self.pending_record = False
                if not eng.error:
                    self.start_session(record=True)
                    return

        idle = not running and not self.busy_task
        can_configure = not self.is_recording and not self.busy_task
        standalone_pico = bool(self.pico_runner and self.pico_runner.active)
        active = self.active_configs()
        has_cam = self.current_cfg is not None

        self.btn_scan.setEnabled(idle)
        self.btn_import.setEnabled(can_configure)
        self.mode_combo.setEnabled(can_configure)
        self.btn_all.setEnabled(can_configure)
        self.btn_none.setEnabled(can_configure)
        self.btn_up.setEnabled(can_configure)
        self.btn_down.setEnabled(can_configure)
        self.btn_detect_chain.setEnabled(can_configure and bool(self.configs))
        self.chk_marker.setEnabled(can_configure)
        self.sp_marker_us.setEnabled(can_configure and self.chk_marker.isChecked())
        self.btn_marker_test.setEnabled(idle and not standalone_pico)
        self.btn_detect_gpio.setEnabled(can_configure and bool(self.configs) and not standalone_pico)
        self.btn_auto_gpio.setEnabled(can_configure and bool(self.configs))
        self.ed_view_name.setEnabled(can_configure and has_cam)
        self.sp_cam_fps.setEnabled(can_configure and has_cam and self.current_mode == "independent")
        self.cb_binning.setEnabled(can_configure and has_cam)
        self.cb_roi_preset.setEnabled(can_configure and has_cam)
        self.cb_bits.setEnabled(can_configure and has_cam)
        self.level_controls.setEnabled(
            has_cam and not (self.is_recording and self.current_cfg.bits == 8)
        )
        self.btn_auto_contrast.setEnabled(
            has_cam and not (self.is_recording and self.current_cfg.bits == 8)
        )
        self.btn_advanced.setEnabled(can_configure and has_cam)
        self.btn_sync_all.setEnabled(can_configure and bool(active))
        self.tabs.widget(2).setEnabled(can_configure)

        self.btn_preview.setEnabled(idle and bool(active))
        self.btn_record.setEnabled(
            not self.busy_task and bool(active) and not self.is_recording and not self.pending_record
        )
        stopping_now = bool(running and (eng.cancel.is_set() or eng.state == "Finalizing"))
        self.btn_stop.setEnabled((running and not stopping_now) or standalone_pico)

        is_live_stream = bool(running and eng.preview and eng.state == "Live" and not stopping_now)
        is_rec_stream = bool(running and not eng.preview and eng.state == "Recording" and not stopping_now)
        is_preparing = bool(
            self.busy_task
            or self.pending_record
            or stopping_now
            or (running and eng.state == "Preparing")
        )
        self._set_busy_cursor(is_preparing)
        self.btn_snapshot.setEnabled(is_live_stream and bool(eng.latest))

        # Button labels & visual mode indicators (Stop mode remains completely clean/neutral)
        if stopping_now:
            if self.btn_stop.text() != "Stopping...":
                self.btn_stop.setText("Stopping...")
            self.btn_preview.setText("Live")
            self.btn_record.setText("Record")
            self.gallery.set_run_state("idle")
            self._set_mode_pill("busy", "STOPPING...")
            tile_badge = ""
        elif self.pending_record or (running and not eng.preview and eng.state == "Preparing"):
            self.btn_record.setText("Starting...")
            self.btn_preview.setText("Live")
            self.btn_stop.setText("Stop")
            self.gallery.set_run_state("record")
            self._set_mode_pill("busy", "STARTING REC...")
            tile_badge = "REC"
        elif running and eng.preview and eng.state == "Preparing":
            self.btn_preview.setText("Starting...")
            self.btn_record.setText("Record")
            self.btn_stop.setText("Stop")
            self.gallery.set_run_state("live")
            self._set_mode_pill("busy", "STARTING LIVE...")
            tile_badge = "LIVE"
        elif is_rec_stream:
            elapsed_s = (time.monotonic_ns() - eng.origin_ns) / 1e9 if eng.origin_ns else 0.0
            self.btn_record.setText("● Recording")
            self.btn_preview.setText("Live")
            self.btn_stop.setText("Stop")
            self.gallery.set_run_state("record")
            self._set_mode_pill("record", f"● REC {elapsed_s:04.1f}s")
            tile_badge = "REC"
        elif is_live_stream:
            self.btn_preview.setText("● Live")
            self.btn_record.setText("Record")
            self.btn_stop.setText("Stop")
            self.gallery.set_run_state("live")
            self._set_mode_pill("live", "● LIVE")
            tile_badge = "LIVE"
        else:
            if self.btn_preview.text() != "Live":
                self.btn_preview.setText("Live")
            if self.btn_record.text() != "Record":
                self.btn_record.setText("Record")
            if self.btn_stop.text() != "Stop":
                self.btn_stop.setText("Stop")
            self.gallery.set_run_state("idle")
            self._set_mode_pill("idle", "")
            tile_badge = ""

        with C.QSignalBlocker(self.roster):
            for i in range(self.roster.count()):
                it = self.roster.item(i)
                flag = C.Qt.ItemFlag.ItemIsUserCheckable
                if bool(it.flags() & flag) == self.is_recording:
                    it.setFlags(it.flags() & ~flag if self.is_recording else it.flags() | flag)

        if self.pico_runner is not None:
            r = self.pico_runner
            _set_text(
                self.lbl_pico_state,
                f"{r.state}: {r.error}" if r.error else f"{r.state} · {r.sent:,} pulses",
            )

        # One-shot auto-contrast (black/white only; gamma untouched) for every active camera on Live start
        if running and eng.preview and self._auto_contrast_pending:
            cur_serial = self.current_cfg.serial if self.current_cfg else None
            for i, cfg in enumerate(self.configs):
                if cfg.serial not in self._auto_contrast_pending:
                    continue
                raw = eng.latest.get(cfg.view_name)
                if raw is None:
                    continue
                stats = sample_histogram(raw)
                new_b, new_w = int(stats["auto_black"]), int(stats["auto_white"])
                updated = replace(cfg, black=new_b, white=new_w)
                self.configs[i] = updated
                if cfg.serial in self.pool.handles:
                    self.pool.handles[cfg.serial].config = updated
                self._auto_contrast_pending.discard(cfg.serial)
                if cfg.serial == cur_serial:
                    self.level_controls.set_values(new_b, new_w, updated.gamma)
            active = self.active_configs()

        shown = list(active)
        cur = self.current_cfg
        if self.view_mode.currentData() == "single" and shown:
            focused = next((c for c in shown if cur and c.serial == cur.serial), shown[0])
            shown = [focused]

        self.gallery.show_keys([c.view_name for c in shown])
        if cur:
            self.gallery.set_focused_key(cur.view_name)

        for c in shown:
            short_m = short_model_name(c.model)
            if self.current_mode == "daisy_chain":
                prefix = f"#{c.chain_order} "
            elif self.current_mode == "pico" and c.gpio_slot in range(1, 6):
                prefix = f"[GP{c.gpio_slot}] "
            else:
                prefix = ""
            title = f"{prefix}{c.view_name}  ·  {short_m}"
            fps_val = eng.live_fps.get(c.view_name, 0.0) if eng else 0.0
            drop_val = eng.dropped.get(c.view_name, 0) if eng else 0
            stall_s = eng.stalled.get(c.view_name) if (running and eng) else None
            if stall_s is not None:
                meta = f"STALLED ({stall_s:.0f}s)"
            elif running:
                meta = f"{fps_val:.1f} FPS" + (f" · drop {drop_val}" if drop_val else "")
            else:
                meta = f"{c.roi[2]}×{c.roi[3]}"
            err = eng.errors.get(c.view_name) if eng else None
            empty = f"Error\n{err}" if err else ("Starting..." if (running and eng.state == "Preparing") else "Idle")
            frame = eng.latest.get(c.view_name) if eng else None
            self.gallery.update_tile(
                c.view_name,
                frame,
                title=title,
                meta=meta,
                black=c.black,
                white=c.white,
                gamma=c.gamma,
                empty_text=empty,
                badge=tile_badge,
            )

        self._update_summaries()
        self._refresh_logs_and_telemetry(eng, running, active)

    def _refresh_logs_and_telemetry(
        self,
        eng: AcquisitionEngine | None,
        running: bool,
        active: list[CameraConfig],
    ) -> None:
        now = time.monotonic()
        if eng is not None and eng.store and now - self._rate_stamp >= 0.8:
            written = eng.store.bytes_written
            self._write_rate = (written - self._rate_bytes) / max(1e-3, now - self._rate_stamp)
            self._rate_stamp, self._rate_bytes = now, written

        if now >= self._next_free_check and not self._free_check_busy:
            self._next_free_check = now + 5.0
            self._free_check_busy = True
            target_dir = self.ed_folder.text().strip() or DEFAULT_WORKSPACE_DIR

            def _probe_free():
                try:
                    self._disk_free_gib = disk_free_gib(target_dir)
                finally:
                    self._free_check_busy = False

            Thread(target=_probe_free, daemon=True).start()

        mode_label = self.mode_combo.currentText()
        rate_suffix = "" if self.current_mode == "independent" else f" @ {self.top_fps.value()} Hz"
        elapsed_s = (
            (time.monotonic_ns() - eng.origin_ns) / 1e9
            if (eng is not None and running and eng.origin_ns)
            else 0.0
        )

        # 1. Fixed Live Telemetry pane (updated in-place, never scrolls)
        state_txt = eng.state if eng is not None else "Idle"
        pulses_txt = f"{eng.pulses_sent:,}" if eng is not None else "0"
        _set_text(
            self.lbl_tel_session,
            f"State:   {state_txt}  ·  {mode_label}{rate_suffix}\n"
            f"Elapsed: {elapsed_s:.1f} s  ·  Pulses: {pulses_txt}",
        )

        used_m = ((eng.buffer.used + eng.pending_bytes) / 2**20) if eng is not None else 0.0
        cap_m = (eng.buffer.capacity / 2**20) if eng is not None else (self.sp_buffer.value() * 1024.0)
        peak_m = (eng.buffer.peak / 2**20) if eng is not None else 0.0
        disk_r = (self._write_rate / 2**20) if (eng is not None and not eng.preview) else 0.0
        free_str = f"{self._disk_free_gib:.1f} GiB" if self._disk_free_gib is not None else "N/A"
        _set_text(
            self.lbl_tel_io,
            f"RAM Buf: {used_m:.0f} / {cap_m:.0f} MiB  ·  Peak: {peak_m:.0f} MiB\n"
            f"Disk IO: {disk_r:.1f} MiB/s  ·  Free: {free_str}",
        )

        if active:
            cam_lines = []
            for c in active:
                n = c.view_name
                fps_v = eng.live_fps.get(n, 0.0) if eng is not None else 0.0
                rx_n = eng.received.get(n, 0) if eng is not None else 0
                sv_n = eng.committed.get(n, 0) if (eng is not None and not eng.preview) else 0
                dp_n = eng.dropped.get(n, 0) if eng is not None else 0
                rt_n = eng.retried.get(n, 0) if eng is not None else 0
                cam_lines.append(
                    f"{n:<8} {fps_v:5.1f} FPS · rx {rx_n:<6} · saved {sv_n:<6} · drop {dp_n:<3} · retry {rt_n}"
                )
            _set_text(self.lbl_tel_cams, "\n".join(cam_lines))
        else:
            _set_text(self.lbl_tel_cams, "No active cameras")

        _set_text(self.lbl_tel_logpath, f"Log: {DIAG.log_path}")

        # 2. Chronological Scrolling Event Log
        self._log_ui_seq, new_lines = DIAG.drain_ui_lines(self._log_ui_seq)
        if new_lines:
            sb = self.log_view.verticalScrollBar()
            stick_bottom = sb.value() >= max(0, sb.maximum() - 12)
            self.log_view.appendPlainText("\n".join(new_lines))
            if stick_bottom:
                sb.setValue(sb.maximum())

        # 3. Concise Single-Line Bottom Status Bar
        if eng is not None and running and eng.state in ("Live", "Recording", "Finalizing"):
            drop_tot = sum(eng.dropped.values())
            if eng.preview:
                _set_text(
                    self.status_line,
                    f"Live  ·  {mode_label}{rate_suffix}  ·  {elapsed_s:.1f} s  ·  {len(eng.received)} camera(s)",
                )
            elif eng.sync.mode == "independent":
                _set_text(
                    self.status_line,
                    f"{eng.state}  ·  {elapsed_s:.1f} s  ·  Saved {sum(eng.committed.values()):,}  ·  "
                    f"Disk {self._write_rate / 2**20:.1f} MiB/s",
                )
            else:
                _set_text(
                    self.status_line,
                    f"{eng.state}  ·  {elapsed_s:.1f} s  ·  {eng.pulses_sent:,} pulses  ·  "
                    f"Drop {drop_tot}  ·  Disk {self._write_rate / 2**20:.1f} MiB/s",
                )
        elif (
            eng is not None
            and not running
            and self._reported_engine is not eng
            and eng.state in ("Complete", "Stopped", "Interrupted")
        ):
            self._reported_engine = eng
            drop_tot = sum(eng.dropped.values())
            if eng.preview:
                _set_text(self.status_line, f"Interrupted  ·  {eng.error}" if eng.error else "Stopped")
            else:
                tail = eng.error or (eng.path.name if eng.path else "")
                _set_text(
                    self.status_line,
                    f"{eng.state}  ·  {eng.pulses_sent:,} pulses  ·  Drop {drop_tot}  ·  {tail}",
                )

    def closeEvent(self, event) -> None:
        if self.busy_task or (self.engine and self.engine.active):
            self.stop_clicked()
            event.ignore()
            self.statusBar().showMessage("Stopping active session before exit...", 3000)
            return
        self.stop_pico_standalone(wait=True)
        for w in list(self.inspector_windows):
            try:
                w.close()
            except Exception:
                pass
        self._persist()
        self.pool.close_all()
        DIAG.close_file()
        event.accept()


def run_recorder(*, rig_path: str | None = None, debug: bool = False) -> int:
    DIAG.install_crash_hooks()
    if debug:
        DIAG.set_debug(True)
    app = W.QApplication(sys.argv[:1])
    style(app)
    window = RecorderWindow(rig_path, debug_override=debug)
    window.show()
    return app.exec()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="multicam recorder", description="Launch the MultiCam Recorder GUI.")
    parser.add_argument("--rig", help="Rig profile TOML file")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    args = parser.parse_args(argv)
    return run_recorder(rig_path=args.rig, debug=args.debug)


if __name__ == "__main__":
    raise SystemExit(main())
