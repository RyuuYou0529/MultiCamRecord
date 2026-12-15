import argparse
from pathlib import Path
import sys
from threading import Thread

from .common import AdaptiveGallery, C, LevelControls, W, button, spin, style
from ..config import DEFAULT_WORKSPACE_DIR, load_rig_profile
from ..diagnostics import DIAG
from ..processing import sample_histogram
from ..session import Inspector


class InspectorWindow(W.QMainWindow):
    def __init__(self, path: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("MultiCam · Inspector")
        self.resize(1180, 700)
        self.data: Inspector | None = None
        self.worker: Thread | None = None
        self.checks: dict[str, W.QCheckBox] = {}
        self.focused_view: str | None = None
        self.single_mode = False
        self.export_message = ""
        self._level_guard = False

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

        self.slider = W.QSlider(C.Qt.Orientation.Horizontal)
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
        self.first, self.last = spin(1, 1, 1), spin(1, 1, 1)
        for label, box in (("Start", self.first), ("End", self.last)):
            controls.addWidget(W.QLabel(label))
            controls.addWidget(box)
        self.export_button = button("Export MP4", self.choose_export)
        controls.addWidget(self.export_button)

        self.info = W.QLabel("Open a .zarr session directory")
        self.info.setObjectName("status")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)

        self.timer = C.QTimer(self)
        self.timer.timeout.connect(lambda: self.step(1))
        self.slider.valueChanged.connect(self.render)
        self.monitor = C.QTimer(self, interval=150)
        self.monitor.timeout.connect(self.check_export)
        self.monitor.start()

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
        if self.data is not None:
            start_dir = str(Path(self.data.session.path).parent)
        else:
            start_dir = str(load_rig_profile().recording.folder or DEFAULT_WORKSPACE_DIR)
        path = W.QFileDialog.getExistingDirectory(self, "Open Session", start_dir)
        if path:
            self.load(path)

    def load(self, path: str | Path) -> None:
        try:
            data = Inspector(path)
        except Exception as exc:
            self.info.setText(str(exc))
            return
        self.timer.stop()
        self.play.setText("Play")
        if self.data is not None and hasattr(self.data.session, "close"):
            self.data.session.close()
        self.data = data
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
        self.first.setRange(1, end)
        self.last.setRange(1, end)
        self.first.setValue(1)
        self.last.setValue(end)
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
        names = [n for n, box in self.checks.items() if box.isChecked()]
        if self.single_mode and names:
            names = [self.focused_view] if self.focused_view in names else names[:1]
        self.gallery.show_keys(names)
        if self.focused_view:
            self.gallery.set_focused_key(self.focused_view)

        mode_label = "Trigger Aligned" if self.data.verified else "Time Aligned"
        summary = [f"{mode_label}  ·  {self.data.time_seconds(tick):.3f} s  ·  Tick {tick + 1}/{self.data.length}"]
        attrs = self.data.root_attrs
        if attrs.get("reason"):
            summary.append(str(attrs["reason"]))
        dropped = attrs.get("dropped") or {}
        try:
            indices = {name: self.data.index_at(name, tick) for name in names}
            if hasattr(self.data.session, "frames_batch"):
                frames = self.data.session.frames_batch([(name, indices[name]) for name in names])
            else:
                frames = {
                    name: (None if indices[name] is None else self.data.session.frame(name, indices[name]))
                    for name in names
                }
            for name in names:
                idx = indices[name]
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
                if idx is not None:
                    fids = self.data.frame_ids.get(name)
                    fid = int(fids[idx]) if (fids is not None and idx < len(fids)) else (idx + 1)
                    summary.append(f"{name} #{fid}")
            self.info.setText("   |   ".join(summary))
            if self.timer.isActive() and hasattr(self.data.session, "prefetch"):
                step_ahead = max(
                    (self.data.session._chunk_frames.get(n, 4) for n in names),
                    default=4,
                )
                next_tick = tick + step_ahead
                if next_tick < self.data.length:
                    self.data.session.prefetch([(n, self.data.index_at(n, next_tick)) for n in names])
        except Exception as exc:
            self.timer.stop()
            self.info.setText(f"Read failed: {exc}")

    def choose_export(self) -> None:
        if not self.data or not self.data.length or self.worker:
            return
        path, _ = W.QFileDialog.getSaveFileName(self, "Export MP4", "", "MP4 (*.mp4)")
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        data = self.data
        names = [n for n, box in self.checks.items() if box.isChecked()]
        start, end = self.first.value() - 1, self.last.value() - 1
        self.export_message = f"Exported {path}"

        def run():
            try:
                data.export(path, names, start, end)
            except Exception as exc:
                self.export_message = f"Export failed: {exc}"

        self.worker = Thread(target=run, daemon=True)
        self.worker.start()
        self.export_button.setEnabled(False)
        self.statusBar().showMessage("Exporting MP4...")

    def check_export(self):
        if self.worker and not self.worker.is_alive():
            self.worker.join()
            self.worker = None
            self.export_button.setEnabled(True)
            self.statusBar().showMessage(self.export_message, 6000)

    def closeEvent(self, event) -> None:
        if self.worker and self.worker.is_alive():
            event.ignore()
            self.statusBar().showMessage("Finishing MP4 export...")
        else:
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
