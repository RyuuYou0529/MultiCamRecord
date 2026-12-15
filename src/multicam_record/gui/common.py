import math
import time
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
import numpy as np

from ..processing import display_gray8, sample_histogram
from ..schema import DEFAULT_GAMMA, MAX_GAMMA, MIN_GAMMA, clamp_gamma


def button(text: str, callback, *, object_name: str = "") -> W.QPushButton:
    widget = W.QPushButton(text)
    if object_name:
        widget.setObjectName(object_name)
    widget.clicked.connect(lambda: callback())
    return widget


def spin(low, high, value, decimals: int | None = None):
    widget = W.QSpinBox() if decimals is None else W.QDoubleSpinBox()
    if decimals is not None:
        widget.setDecimals(decimals)
    widget.setRange(low, high)
    widget.setValue(value)
    return widget


class JumpSlider(W.QSlider):
    """QSlider that jumps directly to the clicked groove position and supports immediate drag."""

    def __init__(self, orientation=C.Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self._groove_drag = False

    def _value_from_point(self, pt: C.QPoint) -> int:
        opt = W.QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            W.QStyle.ComplexControl.CC_Slider,
            opt,
            W.QStyle.SubControl.SC_SliderGroove,
            self,
        )
        handle = self.style().subControlRect(
            W.QStyle.ComplexControl.CC_Slider,
            opt,
            W.QStyle.SubControl.SC_SliderHandle,
            self,
        )
        if self.orientation() == C.Qt.Orientation.Horizontal:
            span = max(1, groove.width() - handle.width())
            pos = pt.x() - groove.x() - handle.width() // 2
            upside_down = opt.upsideDown
        else:
            span = max(1, groove.height() - handle.height())
            pos = pt.y() - groove.y() - handle.height() // 2
            upside_down = not opt.upsideDown
        pos = max(0, min(span, pos))
        return W.QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), pos, span, upside_down
        )

    def mousePressEvent(self, event) -> None:
        if event.button() == C.Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            pt = event.position().toPoint()
            opt = W.QStyleOptionSlider()
            self.initStyleOption(opt)
            handle = self.style().subControlRect(
                W.QStyle.ComplexControl.CC_Slider,
                opt,
                W.QStyle.SubControl.SC_SliderHandle,
                self,
            )
            if not handle.contains(pt):
                val = self._value_from_point(pt)
                self._groove_drag = True
                self.setSliderDown(True)
                self.setSliderPosition(val)
                self.setValue(val)
                self.sliderPressed.emit()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._groove_drag:
            val = self._value_from_point(event.position().toPoint())
            self.setSliderPosition(val)
            self.setValue(val)
            self.sliderMoved.emit(val)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._groove_drag and event.button() == C.Qt.MouseButton.LeftButton:
            self._groove_drag = False
            self.setSliderDown(False)
            self.sliderReleased.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


def style(app: W.QApplication) -> None:
    app.setStyle("Fusion")
    app.setAttribute(C.Qt.ApplicationAttribute.AA_DontUseNativeDialogs, True)
    palette = app.palette()
    roles = G.QPalette.ColorRole
    for role, color in (
        (roles.Window, "#f4f5f8"),
        (roles.WindowText, "#22252a"),
        (roles.Base, "#ffffff"),
        (roles.AlternateBase, "#f7f8fa"),
        (roles.Text, "#22252a"),
        (roles.Button, "#ffffff"),
        (roles.ButtonText, "#22252a"),
        (roles.Highlight, "#dcecff"),
        (roles.HighlightedText, "#104a80"),
        (roles.ToolTipBase, "#ffffff"),
        (roles.ToolTipText, "#22252a"),
        (roles.PlaceholderText, "#6d727b"),
    ):
        palette.setColor(role, G.QColor(color))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(G.QPalette.ColorGroup.Disabled, role, G.QColor("#8a9099"))
    app.setPalette(palette)
    app.setStyleSheet(
        """
        QWidget { font-family: 'Segoe UI', sans-serif; font-size: 13px; }
        QMainWindow, QWidget#page, QStatusBar { background: #f4f5f8; }
        QFrame#panel, QTabWidget::pane, QGroupBox, QListWidget, QMenu,
        QComboBox QAbstractItemView, QToolTip {
            background: white; border: 1px solid #cfd4dc; border-radius: 6px;
        }
        QFrame#panel[runState="live"] {
            background: #f1fbf9; border: 2px solid #0d9488;
        }
        QFrame#panel[runState="record"] {
            background: #fff5f5; border: 2px solid #dc2626;
        }
        QLabel#modePill[runState="live"] {
            background: #0d9488; color: white; border-radius: 4px;
            padding: 3px 12px; min-width: 54px; font-weight: 700; font-size: 12px;
        }
        QLabel#modePill[runState="record"] {
            background: #dc2626; color: white; border-radius: 4px;
            padding: 3px 12px; min-width: 108px; font-weight: 700; font-size: 12px;
            font-family: "Consolas", "Cascadia Mono", monospace;
        }
        QLabel#modePill[runState="busy"] {
            background: #d97706; color: white; border-radius: 4px;
            padding: 3px 12px; min-width: 96px; font-weight: 700; font-size: 12px;
        }
        QFrame#tile {
            background: #ffffff; border: 1px solid #d4d9e1; border-radius: 6px;
        }
        QFrame#tile[focused="true"] {
            border: 2px solid #1a6fc4;
        }
        QTabWidget::pane { top: -1px; }
        QTabBar::tab {
            background: #eef0f4; color: #525862; border: 1px solid #cfd4dc;
            border-top-left-radius: 5px; border-top-right-radius: 5px;
            margin-right: 3px; padding: 6px 14px;
        }
        QTabBar::tab:selected { background: white; color: #155597; border-bottom-color: white; font-weight: 600; }
        QGroupBox { margin-top: 8px; font-weight: 600; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
        QPushButton, QComboBox, QLineEdit, QAbstractSpinBox {
            background: white; border: 1px solid #bcc3cd; border-radius: 5px;
            padding: 3px 8px; min-height: 22px;
        }
        QComboBox:editable QLineEdit, QAbstractSpinBox QLineEdit {
            border: none; padding: 0; min-height: 0;
        }
        QPushButton { padding: 3px 9px; }
        QPushButton:hover, QTabBar::tab:!selected:hover { background: #edf4fc; }
        QPushButton:pressed { background: #dceafa; }
        QPushButton#primary { background: #1866af; color: white; border-color: #1866af; font-weight: 600; }
        QPushButton#primary:hover { background: #135696; }
        QPushButton#record { background: #c6362c; color: white; border-color: #c6362c; font-weight: 600; }
        QPushButton#record:hover { background: #a82a21; }
        QPushButton:disabled, QPushButton#primary:disabled, QPushButton#record:disabled {
            background: #eff1f4; color: #8a9099; border-color: #d8dce3;
        }
        QLabel#status { color: #474d56; }
        QLabel#subtle { color: #646b75; font-size: 12px; }
        QLabel#chain {
            background: #f5f8fc; border: 1px solid #d5e2f2; border-radius: 5px;
            padding: 6px 10px; color: #164878;
        }
        QLabel#telemetryBox {
            background: #f8fafc; border: 1px solid #dce3ec; border-radius: 5px;
            padding: 6px 10px; color: #1e293b;
            font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 12px;
        }
        QPlainTextEdit#eventLog {
            background: #f9fafb; border: 1px solid #d4dae3; border-radius: 5px;
            color: #1f2937; padding: 4px 6px;
            font-family: 'Cascadia Mono', 'Consolas', monospace; font-size: 11.5px;
        }
        """
    )


class LevelControls(W.QWidget):
    """
    Black / White / Gamma controls with [SpinBox + Horizontal Slider].
    Validates typed input only on commit (Enter / focus loss) so mid-typing never clamps.
    """

    levels_changed = C.Signal(int, int, float)

    def __init__(self, *, compact: bool = False):
        super().__init__()
        self._guard = False
        sp_w = 76 if compact else 86
        sl_min_w = 72 if compact else 100

        self.sp_black = spin(0, 65535, 0)
        self.sp_black.setKeyboardTracking(False)
        self.sp_black.setFixedWidth(sp_w)
        self.sl_black = W.QSlider(C.Qt.Orientation.Horizontal)
        self.sl_black.setRange(0, 65534)
        self.sl_black.setMinimumWidth(sl_min_w)

        self.sp_white = spin(0, 65535, 65535)
        self.sp_white.setKeyboardTracking(False)
        self.sp_white.setFixedWidth(sp_w)
        self.sl_white = W.QSlider(C.Qt.Orientation.Horizontal)
        self.sl_white.setRange(1, 65535)
        self.sl_white.setValue(65535)
        self.sl_white.setMinimumWidth(sl_min_w)

        self.sp_gamma = spin(MIN_GAMMA, MAX_GAMMA, DEFAULT_GAMMA, 2)
        self.sp_gamma.setSingleStep(0.05)
        self.sp_gamma.setKeyboardTracking(False)
        self.sp_gamma.setFixedWidth(sp_w)
        self.sl_gamma = W.QSlider(C.Qt.Orientation.Horizontal)
        self.sl_gamma.setRange(int(round(MIN_GAMMA * 100)), int(round(MAX_GAMMA * 100)))
        self.sl_gamma.setValue(int(round(DEFAULT_GAMMA * 100)))
        self.sl_gamma.setMinimumWidth(sl_min_w)

        if compact:
            row = W.QHBoxLayout(self)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(5)
            row.addWidget(W.QLabel("Black"))
            row.addWidget(self.sp_black)
            row.addWidget(self.sl_black, 1)
            row.addSpacing(4)
            row.addWidget(W.QLabel("White"))
            row.addWidget(self.sp_white)
            row.addWidget(self.sl_white, 1)
            row.addSpacing(4)
            row.addWidget(W.QLabel("Gamma"))
            row.addWidget(self.sp_gamma)
            row.addWidget(self.sl_gamma, 1)
        else:
            grid = W.QGridLayout(self)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            grid.addWidget(W.QLabel("Black"), 0, 0)
            grid.addWidget(self.sp_black, 0, 1)
            grid.addWidget(self.sl_black, 0, 2)
            grid.addWidget(W.QLabel("White"), 1, 0)
            grid.addWidget(self.sp_white, 1, 1)
            grid.addWidget(self.sl_white, 1, 2)
            grid.addWidget(W.QLabel("Gamma"), 2, 0)
            grid.addWidget(self.sp_gamma, 2, 1)
            grid.addWidget(self.sl_gamma, 2, 2)
            grid.setColumnStretch(2, 1)

        self.sp_black.valueChanged.connect(lambda v: self._apply_edit("black", v))
        self.sl_black.valueChanged.connect(lambda v: self._apply_edit("black", v))
        self.sp_white.valueChanged.connect(lambda v: self._apply_edit("white", v))
        self.sl_white.valueChanged.connect(lambda v: self._apply_edit("white", v))
        self.sp_gamma.valueChanged.connect(lambda v: self._apply_edit("gamma_sp", v))
        self.sl_gamma.valueChanged.connect(lambda v: self._apply_edit("gamma_sl", v))

    def values(self) -> tuple[int, int, float]:
        self.sp_black.interpretText()
        self.sp_white.interpretText()
        self.sp_gamma.interpretText()
        return (
            int(self.sp_black.value()),
            int(self.sp_white.value()),
            clamp_gamma(self.sp_gamma.value()),
        )

    def set_values(self, black: int, white: int, gamma: float | None = None) -> None:
        b = max(0, min(65534, int(black)))
        w = max(b + 1, min(65535, int(white)))
        g = clamp_gamma(self.sp_gamma.value() if gamma is None else gamma)
        self._guard = True
        try:
            self.sp_black.setValue(b)
            self.sl_black.setValue(b)
            self.sp_white.setValue(w)
            self.sl_white.setValue(w)
            self.sp_gamma.setValue(g)
            self.sl_gamma.setValue(int(round(g * 100)))
        finally:
            self._guard = False

    def _apply_edit(self, source: str, val: float) -> None:
        if self._guard:
            return
        b = int(self.sp_black.value() if source != "black" else val)
        w = int(self.sp_white.value() if source != "white" else val)
        if source == "gamma_sp":
            g = clamp_gamma(val)
        elif source == "gamma_sl":
            g = clamp_gamma(val / 100.0)
        else:
            g = clamp_gamma(self.sp_gamma.value())

        if source == "black":
            b = max(0, min(65534, b))
            if b >= w:
                w = min(65535, b + 1)
        elif source == "white":
            w = max(1, min(65535, w))
            if w <= b:
                b = max(0, w - 1)
        self.set_values(b, w, g)
        self.levels_changed.emit(b, w, g)


class VideoCanvas(W.QWidget):
    """Render grayscale camera image with an optional in-frame histogram overlay."""

    clicked = C.Signal()
    double_clicked = C.Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(120, 110)
        self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Expanding)
        self._qimage: G.QImage | None = None
        self._backing: np.ndarray | None = None
        self._empty_text = "Idle"
        self._frame_token = None
        self._show_hist = True
        self._hist: dict | None = None
        self._next_hist_t = 0.0
        self._black = 0
        self._white = 65535
        self._gamma = DEFAULT_GAMMA
        self._badge = ""

    def set_show_histogram(self, show: bool) -> None:
        if self._show_hist != bool(show):
            self._show_hist = bool(show)
            self.update()

    def set_frame(
        self,
        pixels: np.ndarray | None,
        *,
        black: int = 0,
        white: int = 65535,
        gamma: float = DEFAULT_GAMMA,
        empty_text: str = "Idle",
        badge: str = "",
    ) -> None:
        self._black = int(black)
        self._white = int(white)
        self._gamma = clamp_gamma(gamma)
        badge_changed = self._badge != badge
        self._badge = badge
        if pixels is None:
            if self._qimage is not None or self._empty_text != empty_text or badge_changed:
                self._qimage = None
                self._backing = None
                self._hist = None
                self._frame_token = None
                self._empty_text = empty_text
                self.update()
            return

        token = (id(pixels), self._black, self._white, self._gamma, self.width(), self.height())
        if token == self._frame_token:
            if badge_changed or self._badge == "REC":
                self.update()
            return
        self._frame_token = token

        step = max(
            1,
            min(
                pixels.shape[1] // max(1, self.width()),
                pixels.shape[0] // max(1, self.height()),
            ),
        )
        sub = pixels[::step, ::step]
        img8 = np.ascontiguousarray(display_gray8(sub, self._black, self._white, self._gamma))
        self._backing = img8
        h, w = img8.shape
        self._qimage = G.QImage(img8.data, w, h, img8.strides[0], G.QImage.Format.Format_Grayscale8)

        now = time.monotonic()
        if self._show_hist and (self._hist is None or now >= self._next_hist_t):
            self._hist = sample_histogram(sub)
            self._next_hist_t = now + 0.25
        self.update()

    def mousePressEvent(self, event):
        self.clicked.emit()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = G.QPainter(self)
        painter.setRenderHint(G.QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        painter.fillRect(rect, G.QColor("#1a1d22"))

        if self._qimage is None:
            painter.setPen(G.QColor("#a5acb8"))
            painter.drawText(rect, C.Qt.AlignmentFlag.AlignCenter, self._empty_text)
            if self._badge:
                self._paint_badge(painter, rect)
            return

        scaled = self._qimage.scaled(
            rect.size(),
            C.Qt.AspectRatioMode.KeepAspectRatio,
            C.Qt.TransformationMode.FastTransformation,
        )
        x = (rect.width() - scaled.width()) // 2
        y = (rect.height() - scaled.height()) // 2
        painter.drawImage(x, y, scaled)

        if self._badge:
            self._paint_badge(painter, rect)

        if self._show_hist and self._hist is not None and rect.width() >= 160 and rect.height() >= 90:
            self._paint_histogram(painter, rect)

    def _paint_badge(self, painter: G.QPainter, rect: C.QRect) -> None:
        is_rec = self._badge == "REC"
        if is_rec:
            pen = G.QPen(G.QColor(220, 38, 38, 210))
            pen.setWidth(2)
            painter.setPen(pen)
            painter.setBrush(C.Qt.BrushStyle.NoBrush)
            painter.drawRect(rect.adjusted(1, 1, -1, -1))
            bg = G.QColor(200, 30, 30, 225)
            blink_on = (int(time.monotonic() * 2.5) % 2) == 0
            dot_col = G.QColor(255, 255, 255, 245 if blink_on else 130)
        else:
            bg = G.QColor(13, 148, 136, 215)
            dot_col = G.QColor(167, 243, 208, 250)

        pill = C.QRect(rect.left() + 8, rect.top() + 8, 56, 22)
        painter.setPen(G.QColor(255, 255, 255, 70))
        painter.setBrush(bg)
        painter.drawRoundedRect(pill, 4, 4)

        painter.setPen(C.Qt.PenStyle.NoPen)
        painter.setBrush(dot_col)
        painter.drawEllipse(C.QPoint(pill.left() + 11, pill.center().y() + 1), 3, 3)

        painter.setPen(G.QColor(255, 255, 255, 245))
        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        text_rect = C.QRect(pill.left() + 19, pill.top(), pill.width() - 21, pill.height())
        painter.drawText(
            text_rect,
            C.Qt.AlignmentFlag.AlignLeft | C.Qt.AlignmentFlag.AlignVCenter,
            self._badge,
        )

    def _paint_histogram(self, painter: G.QPainter, rect: C.QRect) -> None:
        box_w = min(156, max(110, rect.width() // 3))
        box_h = 58
        box = C.QRect(rect.right() - box_w - 8, rect.top() + 8, box_w, box_h)

        painter.setPen(G.QColor(255, 255, 255, 70))
        painter.setBrush(G.QColor(15, 18, 24, 185))
        painter.drawRoundedRect(box, 5, 5)

        plot = box.adjusted(6, 6, -6, -15)
        counts = self._hist["counts"]
        peak = max(1, int(counts.max()))
        n_bars = plot.width()
        painter.setPen(G.QColor(92, 184, 255, 220))
        for px in range(n_bars):
            b0 = (px * 256) // n_bars
            b1 = max(b0 + 1, ((px + 1) * 256) // n_bars)
            val = int(counts[b0:b1].max())
            bar_h = round((val / peak) * plot.height())
            if bar_h > 0:
                bx = plot.left() + px
                painter.drawLine(bx, plot.bottom(), bx, plot.bottom() - bar_h)

        domain = self._hist["max_domain"]
        if domain == 65535:
            bx_pos = plot.left() + round((self._black / 65535.0) * (plot.width() - 1))
            wx_pos = plot.left() + round((self._white / 65535.0) * (plot.width() - 1))
            painter.setPen(G.QColor(255, 196, 86, 150))
            painter.drawLine(bx_pos, plot.top(), bx_pos, plot.bottom())
            painter.drawLine(wx_pos, plot.top(), wx_pos, plot.bottom())

            # Draw tone-mapping transfer curve (linear when gamma == 1.0, curved otherwise)
            curve = G.QPainterPath()
            span_x = max(1, wx_pos - bx_pos)
            for k in range(17):
                t = k / 16.0
                px_x = bx_pos + t * span_x
                py_y = plot.bottom() - (t ** self._gamma) * plot.height()
                if k == 0:
                    curve.moveTo(px_x, py_y)
                else:
                    curve.lineTo(px_x, py_y)
            curve_pen = G.QPen(G.QColor(255, 210, 96, 235))
            curve_pen.setWidthF(1.3)
            painter.setPen(curve_pen)
            painter.setBrush(C.Qt.BrushStyle.NoBrush)
            painter.drawPath(curve)

        painter.setPen(G.QColor(225, 230, 238, 225))
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        label_rect = C.QRect(box.left() + 6, box.bottom() - 13, box.width() - 12, 12)
        g_tag = f" · γ{self._gamma:.2f}" if abs(self._gamma - 1.0) >= 0.01 else ""
        painter.drawText(
            label_rect,
            C.Qt.AlignmentFlag.AlignLeft | C.Qt.AlignmentFlag.AlignVCenter,
            f"{self._hist['min_val']}–{self._hist['max_val']}{g_tag}",
        )


class VideoTile(W.QFrame):
    selected = C.Signal(str)
    enlarged = C.Signal(str)

    def __init__(self, key: str):
        super().__init__()
        self.key = key
        self.setObjectName("tile")
        self.setProperty("focused", False)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 6)
        layout.setSpacing(4)

        header = W.QHBoxLayout()
        header.setContentsMargins(2, 0, 2, 0)
        self.title = W.QLabel(key)
        self.title.setStyleSheet("font-weight: 600; color: #1f242b;")
        self.meta = W.QLabel("")
        self.meta.setObjectName("subtle")
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.meta)
        layout.addLayout(header)

        self.canvas = VideoCanvas()
        self.canvas.clicked.connect(lambda: self.selected.emit(self.key))
        self.canvas.double_clicked.connect(lambda: self.enlarged.emit(self.key))
        layout.addWidget(self.canvas, 1)

    def set_focused(self, focused: bool) -> None:
        if bool(self.property("focused")) != bool(focused):
            self.setProperty("focused", bool(focused))
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()


class AdaptiveGallery(W.QFrame):
    """Adaptive MxK grid gallery for N cameras with optional single-view focus."""

    selected = C.Signal(str)
    enlarged = C.Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setProperty("runState", "idle")
        self.grid = W.QGridLayout(self)
        self.grid.setContentsMargins(10, 10, 10, 10)
        self.grid.setSpacing(8)
        self.tiles: dict[str, VideoTile] = {}
        self._keys: list[str] = []
        self._show_hist = True
        self._focused_key: str | None = None
        self._empty = W.QLabel("No active cameras selected")
        self._empty.setAlignment(C.Qt.AlignmentFlag.AlignCenter)
        self._empty.setObjectName("subtle")
        self.grid.addWidget(self._empty, 0, 0)

    def set_run_state(self, state: str) -> None:
        if self.property("runState") != state:
            self.setProperty("runState", state)
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()

    def set_show_histogram(self, show: bool) -> None:
        self._show_hist = bool(show)
        for tile in self.tiles.values():
            tile.canvas.set_show_histogram(self._show_hist)

    def set_focused_key(self, key: str | None) -> None:
        self._focused_key = key
        for k, tile in self.tiles.items():
            tile.set_focused(k == key)

    def show_keys(self, keys: list[str]) -> None:
        if keys == self._keys:
            return
        self._keys = list(keys)
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None and w is not self._empty:
                w.deleteLater()
        for r in range(10):
            self.grid.setRowStretch(r, 0)
            self.grid.setColumnStretch(r, 0)
        self.tiles.clear()

        if not keys:
            self._empty.show()
            self.grid.addWidget(self._empty, 0, 0)
            return

        self._empty.hide()
        n = len(keys)
        cols = 1 if n == 1 else (2 if n <= 4 else (3 if n <= 9 else math.ceil(math.sqrt(n))))
        rows = math.ceil(n / cols)
        for r in range(rows):
            self.grid.setRowStretch(r, 1)
        for c in range(cols):
            self.grid.setColumnStretch(c, 1)

        for idx, key in enumerate(keys):
            tile = VideoTile(key)
            tile.canvas.set_show_histogram(self._show_hist)
            tile.set_focused(key == self._focused_key)
            tile.selected.connect(self.selected.emit)
            tile.enlarged.connect(self.enlarged.emit)
            self.grid.addWidget(tile, idx // cols, idx % cols)
            self.tiles[key] = tile

    def update_tile(
        self,
        key: str,
        pixels: np.ndarray | None,
        *,
        title: str | None = None,
        meta: str = "",
        black: int = 0,
        white: int = 65535,
        gamma: float = DEFAULT_GAMMA,
        empty_text: str = "Idle",
        badge: str = "",
    ) -> None:
        tile = self.tiles.get(key)
        if tile is None:
            return
        if title is not None and tile.title.text() != title:
            tile.title.setText(title)
        if tile.meta.text() != meta:
            tile.meta.setText(meta)
        tile.canvas.set_frame(
            pixels, black=black, white=white, gamma=gamma, empty_text=empty_text, badge=badge
        )
