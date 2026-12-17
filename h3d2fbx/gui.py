"""Drag-and-drop desktop app.  Run:  python -m h3d2fbx.gui"""
import os
import sys
import traceback

import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, QObject, Signal, QRunnable, QThreadPool
from PySide6.QtGui import QPainter, QPainterPath, QPen, QColor, QFont, QPolygonF, QLinearGradient
from PySide6.QtWidgets import (
    QApplication, QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QComboBox, QCheckBox, QDoubleSpinBox, QPushButton, QFileDialog, QListWidget,
    QListWidgetItem, QGroupBox, QPlainTextEdit, QSlider, QSplitter, QSpinBox, QLineEdit,
    QFrame, QSizePolicy, QScrollArea, QToolButton)

from . import __version__
from .conventions import (InputConvention, OutputConvention, PRESETS_IN, AXES, UNITS,
                          guess_input_convention)
from .convert import Job, run, source_joints
from .figure import figure_parts, NECK_PART
from .loader import load_motion
from .loop import match_costs, suggest_loops, make_loop
from .rotmath import EULER_ORDERS
from .skeleton import PARENTS, MIRROR
from .solver import SolveOptions

LEFT_JOINTS = {1, 4, 7, 10, 13, 16, 18, 20}
RIGHT_JOINTS = {MIRROR[j] for j in LEFT_JOINTS}

OUT_PRESETS = {
    "Unity (Y-up, faces +Z, cm)": dict(up="Y", facing="+Z", unit="cm"),
    "Blender / 3ds Max (Z-up, cm)": dict(up="Z", facing="+Z", unit="cm"),
    "Unreal (Z-up, faces +X, cm)": dict(up="Z", facing="+X", unit="cm"),
    "Custom": None,
}


# --------------------------------------------------------------- preview --

# Colours: a warm near-black ground, ivory text and one champagne gold, used
# for the head marker, the loop end and the Export button.
C = {
    "bg": "#0e0f11", "stage": "#141518", "panel": "#18191c", "field": "#222327",
    "field_hi": "#2a2b30", "text": "#ece7df", "muted": "#8f8b84", "faint": "#5f5c57",
    "gold": "#c8a96a", "gold_hi": "#d8bc85", "gold_ink": "#16130d", "select": "#4a3f2b",
    "grid": "#24262b", "left": "#82a6d2", "right": "#d08b7e", "spine": "#e4ded4",
    "axis_fwd": "#8dbb92", "clay": "#b3ada4", "clay_left": "#8f9fb5", "clay_right": "#bba394", "axis_left": "#c99a6b", "axis_up": "#7f9cc4", "good": "#a7caa9",
}


def _mix(a, b, t):
    a, b = QColor(a), QColor(b)
    return QColor(int(a.red() + (b.red() - a.red()) * t), int(a.green() + (b.green() - a.green()) * t),
                  int(a.blue() + (b.blue() - a.blue()) * t))

class Preview(QWidget):
    """Orthographic stick-figure viewer of the motion in the canonical frame
    (after the input convention is applied). Drag to orbit."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 200)
        self.joints = None
        self.frame = 0
        self.yaw = np.radians(35)
        self.pitch = np.radians(15)
        self._drag = None
        self.fps = 20.0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.on_frame = None
        self.drop_hint = False
        self.style = "figure"          # or "skeleton"

    def set_style(self, style):
        self.style = style
        self.update()

    def set_drop_hint(self, on):
        self.drop_hint = on
        self.update()

    def set_motion(self, joints, fps):
        self.joints = joints
        if joints is None:
            self.timer.stop()
            self.update()
            return
        self.fps = fps or 20.0
        self.frame = 0
        self.timer.start(int(1000 / self.fps))
        self.update()

    def play(self, on):
        if on and self.joints is not None:
            self.timer.start(int(1000 / self.fps))
        else:
            self.timer.stop()

    def set_frame(self, f):
        self.frame = f
        self.update()

    def _tick(self):
        if self.joints is None:
            return
        self.frame = (self.frame + 1) % len(self.joints)
        if self.on_frame:
            self.on_frame(self.frame)
        self.update()

    def mousePressEvent(self, e):
        self._drag = e.position()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            d = e.position() - self._drag
            self._drag = e.position()
            self.yaw -= d.x() * 0.01
            self.pitch = float(np.clip(self.pitch + d.y() * 0.01, -1.4, 1.4))
            self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None

    def _project(self, p, center, scale):
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        x = cy * p[..., 0] - sy * p[..., 2]
        z = sy * p[..., 0] + cy * p[..., 2]
        y = cp * p[..., 1] - sp * z
        return np.stack([center[0] + x * scale, center[1] - y * scale], -1)

    def _depth(self, p):
        """Distance toward the viewer (bigger is nearer)."""
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        z = sy * p[..., 0] + cy * p[..., 2]
        return sp * p[..., 1] + cp * z

    def _draw_figure(self, qp, joints, center, scale):
        height = float(np.ptp(self.joints[0][:, 1]))
        parts = figure_parts(joints, height)
        # soft contact shadow on the floor under the pelvis
        ring = np.linspace(0, 2 * np.pi, 40)
        floor = np.stack([joints[0, 0] + 0.32 * np.cos(ring), np.zeros_like(ring),
                          joints[0, 2] + 0.22 * np.sin(ring)], -1)
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor(0, 0, 0, 70))
        qp.drawPolygon(QPolygonF([QPointF(*q) for q in self._project(floor, center, scale)]))
        base = {0: QColor(C["clay"]), 1: QColor(C["clay_left"]), 2: QColor(C["clay_right"])}
        light = np.array([-0.45, -0.9])
        keys = [float(self._depth((c[0] + c[1]) / 2)) for c in parts]
        # the head group (jaw, skull, nose: the last three parts) is drawn as
        # one piece; the nose goes on top unless it is clearly on the far side
        head = keys[-2]
        keys[-3] = head - 1e-4
        keys[NECK_PART] = min(keys[NECK_PART], head - 3e-4)
        keys[-1] = head + 1e-4 if keys[-1] > head - parts[-2][2] * 0.4 else head - 2e-4
        order = [parts[i] for i in np.argsort(keys, kind="stable")]
        for a, b, ra, rb, side in order:
            (pa, pb) = self._project(np.stack([a, b]), center, scale)
            ra, rb = ra * scale, rb * scale
            d = pb - pa
            ln = float(np.hypot(*d))
            n = np.array([-d[1], d[0]]) / ln if ln > 1e-6 else light.copy()
            if n @ light < 0:
                n = -n
            # two end circles and the cone between them, drawn as separate
            # shapes so no winding direction can cut holes where they overlap
            shapes = [QPainterPath()]
            shapes[0].addEllipse(QPointF(*pa), ra, ra)
            if ln > 1e-6:
                end = QPainterPath()
                end.addEllipse(QPointF(*pb), rb, rb)
                cone = QPainterPath()
                cone.addPolygon(QPolygonF([QPointF(*(pa + n * ra)), QPointF(*(pb + n * rb)),
                                           QPointF(*(pb - n * rb)), QPointF(*(pa - n * ra))]))
                cone.closeSubpath()
                shapes += [end, cone]
            mid, r = (pa + pb) / 2, max(ra, rb)
            g = QLinearGradient(QPointF(*(mid + n * r)), QPointF(*(mid - n * r)))
            col = base[side]
            g.setColorAt(0.0, col.lighter(122))
            g.setColorAt(0.4, col)
            g.setColorAt(1.0, col.darker(175))
            # a thin dark rim first, then the fill on top hides its inner arcs
            qp.setBrush(Qt.NoBrush)
            qp.setPen(QPen(QColor(8, 8, 10, 140), 1.6))
            for shape in shapes:
                qp.drawPath(shape)
            qp.setPen(Qt.NoPen)
            qp.setBrush(g)
            for shape in shapes:
                qp.drawPath(shape)

    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), QColor(C["bg"]))
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor(C["stage"]))
        qp.drawRoundedRect(QRectF(self.rect()), 14, 14)
        qp.setBrush(Qt.NoBrush)
        w, h = self.width(), self.height()
        if self.drop_hint:
            qp.setPen(QPen(QColor(C["gold"]), 1.5, Qt.DashLine))
            qp.drawRoundedRect(QRectF(self.rect()).adjusted(8, 8, -8, -8), 10, 10)
        if self.joints is None:
            qp.setPen(QColor(C["text"]))
            f = qp.font()
            f.setPointSizeF(f.pointSizeF() * 1.45)
            f.setWeight(QFont.Light)
            qp.setFont(f)
            qp.drawText(self.rect().adjusted(0, -24, 0, -24), Qt.AlignCenter,
                        "Drop a .npy or .npz motion file anywhere in this window")
            f.setPointSizeF(f.pointSizeF() / 1.45)
            f.setWeight(QFont.Normal)
            qp.setFont(f)
            qp.setPen(QColor(C["muted"]))
            qp.drawText(self.rect().adjusted(0, 24, 0, 24), Qt.AlignCenter,
                        "HumanML3D joints, 263-dim features or MDM results")
            return
        J = self.joints
        root = J[self.frame, 0] * np.array([1, 0, 1])
        height = max(float(np.ptp(J[..., 1])), 1.0)
        scale = 0.7 * min(w, h) / height
        center = (w / 2, h * 0.82)
        # floor grid around the character
        qp.setPen(QPen(QColor(C["grid"]), 1))
        g = np.arange(-2, 2.01, 0.5)
        for v in g:
            a = self._project(np.array([[v, 0, -2], [v, 0, 2]]), center, scale)
            b = self._project(np.array([[-2, 0, v], [2, 0, v]]), center, scale)
            qp.drawLine(QPointF(*a[0]), QPointF(*a[1]))
            qp.drawLine(QPointF(*b[0]), QPointF(*b[1]))
        # world axes: +Z forward (green arrow), +X (character left) (orange)
        o = self._project(np.zeros(3), center, scale)
        for vec, col, lab in (((0, 0, 0.6), QColor(C["axis_fwd"]), "+Z fwd"),
                              ((0.6, 0, 0), QColor(C["axis_left"]), "+X left"),
                              ((0, 0.6, 0), QColor(C["axis_up"]), "+Y up")):
            e = self._project(np.array(vec, float), center, scale)
            qp.setPen(QPen(col, 1.5))
            qp.drawLine(QPointF(*o), QPointF(*e))
            qp.drawText(QPointF(*e) + QPointF(4, -4), lab)
        pts = self._project(J[self.frame] - root, center, scale)
        if self.style == "figure":
            self._draw_figure(qp, J[self.frame] - root, center, scale)
            qp.setPen(QColor(C["muted"]))
            qp.drawText(16, 26, f"Frame {self.frame + 1} of {len(J)}")
            qp.drawText(16, h - 16, "Blue-grey limbs are the left side. At frame 1 the figure should "
                                    "stand and face the green arrow. Drag to orbit.")
            return
        for j in range(1, len(PARENTS)):
            col = QColor(C["left"]) if j in LEFT_JOINTS else (
                QColor(C["right"]) if j in RIGHT_JOINTS else QColor(C["spine"]))
            qp.setPen(QPen(col, 3.5, Qt.SolidLine, Qt.RoundCap))
            qp.drawLine(QPointF(*pts[PARENTS[j]]), QPointF(*pts[j]))
        qp.setBrush(QColor(C["gold"]))
        qp.setPen(Qt.NoPen)
        qp.drawEllipse(QPointF(*pts[15]), 6.5, 6.5)
        qp.setPen(QColor(C["muted"]))
        qp.drawText(16, 26, f"Frame {self.frame + 1} of {len(J)}")
        qp.drawText(16, h - 16, "Blue is the left side. At frame 1 the figure should stand and face the green arrow. Drag to orbit.")



# ----------------------------------------------------------- match strip --
class MatchStrip(QWidget):
    """How well every frame matches the loop start (green = good loop end).
    Click to set the end, shift-click to set the start."""

    def __init__(self, on_pick):
        super().__init__()
        self.setMinimumHeight(30)
        self.setMaximumHeight(30)
        self.costs = None
        self.start = self.end = 0
        self.on_pick = on_pick
        self.setToolTip("How well each frame matches the loop start: bright green = good place to end.\n"
                        "Click: set end.  Shift-click: set start.")

    def set_state(self, costs, start, end):
        self.costs, self.start, self.end = costs, start, end
        self.update()

    def _x(self, f, n):
        return (f + 0.5) / n * self.width()

    def mousePressEvent(self, e):
        if self.costs is None:
            return
        n = len(self.costs)
        f = int(np.clip(e.position().x() / self.width() * n, 0, n - 1))
        self.on_pick(f, bool(e.modifiers() & Qt.ShiftModifier))

    def paintEvent(self, _):
        qp = QPainter(self)
        qp.fillRect(self.rect(), QColor(C["field"]))
        if self.costs is None:
            return
        row = self.costs[self.start]
        n = len(row)
        lo, hi = 0.0, max(np.percentile(row, 90), 1e-6)
        w = self.width() / n
        for j in range(n):
            t = 1.0 - float(np.clip((row[j] - lo) / (hi - lo), 0, 1)) ** 0.6   # 1 = good match
            col = _mix(C["field"], C["good"], t)
            if not (self.start <= j <= self.end):
                col = col.darker(220)
            qp.fillRect(QRectF(j * w, 0, w + 1, self.height()), col)
        for f, colr in ((self.start, QColor(C["text"])), (self.end, QColor(C["gold"]))):
            qp.setPen(QPen(colr, 2))
            x = self._x(f, n)
            qp.drawLine(QPointF(x, 0), QPointF(x, self.height()))


# ------------------------------------------------------ collapsible box --
class Section(QWidget):
    """A titled panel that collapses to its header when clicked."""

    def __init__(self, title, expanded=True):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.toggle = QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.toggle.setObjectName("sectionHead")
        self.body = QFrame()
        self.body.setObjectName("sectionBody")
        self.body.setVisible(expanded)
        self.toggle.toggled.connect(self._toggled)
        lay.addWidget(self.toggle)
        lay.addWidget(self.body)

    def _toggled(self, on):
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)

# --------------------------------------------------------------- worker --
class _Signals(QObject):
    done = Signal(object, object)     # (item, info or exception text)


class _Task(QRunnable):
    def __init__(self, job, item):
        super().__init__()
        self.job, self.item = job, item
        self.sig = _Signals()

    def run(self):
        try:
            info = run(self.job, log=lambda *a: None)
            self.sig.done.emit(self.item, info)
        except Exception as e:  # noqa: BLE001
            self.sig.done.emit(self.item, f"{e}\n{traceback.format_exc(limit=2)}")


# ----------------------------------------------------------- main window --
def _combo(items, current=None):
    c = QComboBox()
    c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(6)
    c.addItems(list(items))
    if current is not None:
        c.setCurrentText(current)
    return c


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"HumanML3D → FBX  ({__version__})")
        self._fit_to_screen()
        self.setAcceptDrops(True)
        self.pool = QThreadPool.globalInstance()
        self._busy_presets = False
        self.current_path = None
        self.current_src = None
        self.current_canon = None
        self.loop_state = {}
        self.exported = {}          # (path, sample) -> settings snapshot of the last export

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        grid = QGridLayout(root)
        grid.setContentsMargins(24, 16, 24, 16)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(12)
        grid.setColumnStretch(0, 5)
        grid.setColumnStretch(1, 2)

        # title (top left) ------------------------------------------------
        title = QLabel("HumanML3D → FBX")
        title.setObjectName("title")
        grid.addWidget(title, 0, 0)

        # scope (top right): which file and sample the panel edits ---------
        scope = QHBoxLayout()
        self.file_combo = QComboBox()
        self.file_combo.setPlaceholderText("No file yet")
        self.file_combo.setMinimumContentsLength(14)
        self.file_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.file_combo.currentIndexChanged.connect(self._combo_picked)
        add_btn = QPushButton("Add files…")
        add_btn.clicked.connect(self._browse)
        self.sample_spin = QSpinBox()
        self.sample_spin.setPrefix("sample ")
        self.sample_spin.valueChanged.connect(lambda _: self.refresh_preview())
        scope.addWidget(self.file_combo, 1)
        scope.addWidget(self.sample_spin)
        scope.addWidget(add_btn)
        grid.addLayout(scope, 0, 1)

        # hidden model of the file list (status text + path per row)
        self.files = QListWidget()
        self.files.hide()
        self.files.currentItemChanged.connect(self._select_item)

        # work (left): the preview and everything that changes it in time --
        work = QVBoxLayout()
        work.setSpacing(8)
        self.preview = Preview()
        work.addWidget(self.preview, 1)
        pr = QHBoxLayout()
        self.play_btn = QPushButton("Pause")
        self.play_btn.setCheckable(True)
        self.play_btn.setFixedWidth(72)
        self.play_btn.toggled.connect(lambda on: (self.preview.play(not on),
                                                  self.play_btn.setText("Play" if on else "Pause")))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        self.preview.on_frame = lambda f: (self.slider.blockSignals(True), self.slider.setValue(f),
                                           self.slider.blockSignals(False))
        self.view_combo = QComboBox()
        self.view_combo.addItems(["Figure", "Skeleton"])
        self.view_combo.setToolTip("Show the motion on a simple body or as a stick skeleton")
        self.view_combo.currentTextChanged.connect(lambda t: self.preview.set_style(t.lower()))
        pr.addWidget(self.play_btn)
        pr.addWidget(self.slider, 1)
        pr.addWidget(self.view_combo)
        work.addLayout(pr)
        self.info = QLabel("")
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        work.addWidget(self.info)
        work.addWidget(self._loop_box())
        grid.addLayout(work, 1, 0, 2, 1)

        # tools (right): contrasting panel with the settings ---------------
        panel = QFrame()
        panel.setObjectName("panel")
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(18, 6, 14, 12)
        pl.setSpacing(6)
        pl.addWidget(self._input_box())
        pl.addWidget(self._output_box())
        pl.addWidget(self._solve_box())
        pl.addStretch(1)
        scroll = QScrollArea()
        scroll.setObjectName("panelScroll")
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(360)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        grid.addWidget(scroll, 1, 1)
        grid.setRowStretch(1, 1)

        # actions (bottom right): the one main command, its state, the log --
        actions = QVBoxLayout()
        actions.setSpacing(6)
        row = QHBoxLayout()
        self.convert_btn = QPushButton("Export FBX")
        self.convert_btn.setObjectName("primary")
        self.convert_btn.setMinimumHeight(40)
        self.convert_btn.clicked.connect(self.convert_selected)
        self.convert_all_btn = QPushButton("Export all files")
        self.convert_all_btn.clicked.connect(self.convert_all)
        row.addWidget(self.convert_btn, 1)
        row.addWidget(self.convert_all_btn)
        actions.addLayout(row)
        self.state_label = QLabel("Drop a motion file to begin.")
        self.state_label.setObjectName("state")
        self.state_label.setWordWrap(True)
        actions.addWidget(self.state_label)
        row2 = QHBoxLayout()
        self.auto = QCheckBox("Export right away on drop")
        self.auto.setChecked(True)
        self.log_toggle = QToolButton()
        self.log_toggle.setText("Show log")
        self.log_toggle.setCheckable(True)
        row2.addWidget(self.auto, 1)
        row2.addWidget(self.log_toggle)
        actions.addLayout(row2)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFixedHeight(90)
        self.log.hide()
        self.log_toggle.toggled.connect(lambda on: (self.log.setVisible(on),
                                                    self.log_toggle.setText("Hide log" if on else "Show log")))
        actions.addWidget(self.log)
        grid.addLayout(actions, 2, 1)

        self._apply_in_preset(self.in_preset.currentText())
        self._apply_out_preset(self.out_preset.currentText())
        for w in (self.in_up, self.in_fwd, self.in_hand, self.in_unit, self.out_up, self.out_face,
                  self.out_unit, self.out_fps, self.out_euler, self.out_fmt, self.out_root):
            w.currentTextChanged.connect(lambda *_: self._update_state())
        for w in (self.in_swap, self.symm, self.upright):
            w.toggled.connect(lambda *_: self._update_state())
        for w in (self.in_fps, self.smooth):
            w.valueChanged.connect(lambda *_: self._update_state())
        self.log_line("Ready. Default settings match HumanML3D data and a Unity Humanoid rig.")

    # ---- drag and drop anywhere in the window
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.preview.set_drop_hint(True)

    def dragLeaveEvent(self, e):
        self.preview.set_drop_hint(False)

    def dropEvent(self, e):
        self.preview.set_drop_hint(False)
        files = [u.toLocalFile() for u in e.mimeData().urls()]
        files = [f for f in files if f.lower().endswith((".npy", ".npz"))]
        if files:
            self.add_files(files)
        else:
            self.state_label.setText("Only .npy and .npz files can be converted.")

    def _browse(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose motion files", "", "Motion (*.npy *.npz)")
        if files:
            self.add_files(files)

    def _sync_combo(self):
        self.file_combo.blockSignals(True)
        cur = self.files.currentRow()
        self.file_combo.clear()
        for i in range(self.files.count()):
            self.file_combo.addItem(self.files.item(i).text())
        self.file_combo.setCurrentIndex(cur)
        self.file_combo.blockSignals(False)

    def _combo_picked(self, idx):
        if 0 <= idx < self.files.count():
            self.files.setCurrentRow(idx)

    # ---- export state ("draft" vs exported)
    def _settings_snapshot(self):
        key = self._loop_key()
        return (repr(self.input_convention()), repr(self.output_convention()), repr(self.solve_options()),
                repr(self.loop_for(*key)) if key else "")

    def _update_state(self):
        key = self._loop_key()
        if key is None:
            self.state_label.setText("Drop a motion file to begin.")
            return
        done = self.exported.get(key)
        if done is None:
            self.state_label.setText("Not exported yet.")
        elif done[0] != self._settings_snapshot():
            self.state_label.setText(f"Settings changed since the last export to {os.path.basename(done[1])}.")
        else:
            self.state_label.setText(f"Exported to {done[1]}")

    def _fit_to_screen(self):
        self.setMinimumSize(820, 560)
        scr = QApplication.primaryScreen()
        if scr is None:
            self.resize(1200, 800)
            return
        g = scr.availableGeometry()
        w = min(1240, int(g.width() * 0.95))
        h = min(900, int(g.height() * 0.92))
        self.resize(w, h)
        self.move(g.x() + (g.width() - w) // 2, g.y() + (g.height() - h) // 2)

    # ---- settings boxes
    def _input_box(self):
        box = Section("Source file layout")
        g = QGridLayout(box.body)
        self.in_preset = _combo(list(PRESETS_IN) + ["Custom"])
        self.in_preset.currentTextChanged.connect(self._apply_in_preset)
        self.in_up = _combo(AXES, "+Y")
        self.in_fwd = _combo(AXES, "+Z")
        self.in_hand = _combo(["right", "left"], "right")
        self.in_unit = _combo(UNITS, "m")
        self.in_swap = QCheckBox("Left/right labels are swapped")
        self.in_fps = QDoubleSpinBox()
        self.in_fps.setRange(1, 1000)
        self.in_fps.setValue(20)
        self.in_fps.setSuffix(" fps")
        self.detect_btn = QPushButton("Auto-detect")
        self.detect_btn.clicked.connect(self.autodetect)
        self.mean_edit, self.std_edit = QLineEdit(), QLineEdit()
        for e, what in ((self.mean_edit, "Mean.npy"), (self.std_edit, "Std.npy")):
            e.setPlaceholderText(f"{what} (normalised 263-dim only)")
        mean_btn, std_btn = QPushButton("…"), QPushButton("…")
        mean_btn.clicked.connect(lambda: self._pick(self.mean_edit))
        std_btn.clicked.connect(lambda: self._pick(self.std_edit))
        rows = [("Preset", self.in_preset), ("Up axis", self.in_up), ("Character faces", self.in_fwd),
                ("Handedness", self.in_hand), ("Length unit", self.in_unit), ("Frame rate", self.in_fps)]
        for i, (lab, w) in enumerate(rows):
            g.addWidget(QLabel(lab), i, 0)
            g.addWidget(w, i, 1, 1, 2)
        r = len(rows)
        g.addWidget(self.in_swap, r, 0, 1, 2)
        g.addWidget(self.detect_btn, r, 2)
        g.addWidget(self.mean_edit, r + 1, 0, 1, 2)
        g.addWidget(mean_btn, r + 1, 2)
        g.addWidget(self.std_edit, r + 2, 0, 1, 2)
        g.addWidget(std_btn, r + 2, 2)
        for w in (self.in_up, self.in_fwd, self.in_hand, self.in_unit):
            w.currentTextChanged.connect(self._in_changed)
        self.in_swap.toggled.connect(self._in_changed)
        self.in_fps.valueChanged.connect(self._in_changed)
        return box

    def _output_box(self):
        box = Section("FBX file")
        g = QGridLayout(box.body)
        self.out_preset = _combo(OUT_PRESETS)
        self.out_preset.currentTextChanged.connect(self._apply_out_preset)
        self.out_up = _combo(["Y", "Z"], "Y")
        self.out_face = _combo(["+Z", "-Z", "+X", "-X"], "+Z")
        self.out_unit = _combo(["cm", "m"], "cm")
        self.out_fps = _combo(["keep source", "24", "25", "30", "50", "60"], "keep source")
        self.out_euler = _combo(EULER_ORDERS, "XYZ")
        self.out_fmt = _combo(["binary", "ASCII"], "binary")
        self.out_root = _combo(["full root motion", "in place (lock X/Z)", "in place (lock X/Y/Z)"])
        self.out_dir = QLineEdit()
        self.out_dir.setPlaceholderText("same folder as the input file")
        dir_btn = QPushButton("…")
        dir_btn.clicked.connect(self._pick_dir)
        rows = [("Target", self.out_preset), ("Up axis", self.out_up), ("Character faces", self.out_face),
                ("Units", self.out_unit), ("Frame rate", self.out_fps), ("Euler order", self.out_euler),
                ("File format", self.out_fmt), ("Root motion", self.out_root)]
        for i, (lab, w) in enumerate(rows):
            g.addWidget(QLabel(lab), i, 0)
            g.addWidget(w, i, 1, 1, 2)
        g.addWidget(QLabel("Save to"), len(rows), 0)
        g.addWidget(self.out_dir, len(rows), 1)
        g.addWidget(dir_btn, len(rows), 2)
        for w in (self.out_up, self.out_face, self.out_unit):
            w.currentTextChanged.connect(self._out_changed)
        return box

    def _solve_box(self):
        box = Section("Fitting", expanded=False)
        g = QGridLayout(box.body)
        self.smooth = QDoubleSpinBox()
        self.smooth.setRange(0, 10)
        self.smooth.setSingleStep(0.5)
        self.smooth.setSuffix(" frames")
        self.symm = QCheckBox("Symmetric skeleton (prettier rig, slightly less exact)")
        self.upright = QCheckBox("Upright head in rest pose")
        g.addWidget(QLabel("Jitter smoothing"), 0, 0)
        g.addWidget(self.smooth, 0, 1)
        g.addWidget(self.symm, 1, 0, 1, 2)
        g.addWidget(self.upright, 2, 0, 1, 2)
        return box

    # ---- loop tool
    def _loop_box(self):
        box = Section("Loop", expanded=True)
        g = QGridLayout(box.body)
        self.loop_on = QCheckBox("Export as a seamless loop")
        self.loop_on.toggled.connect(self._loop_changed)
        self.loop_pick = QComboBox()
        self.loop_pick.currentIndexChanged.connect(self._loop_suggestion_picked)
        self.loop_start = QSlider(Qt.Horizontal)
        self.loop_end = QSlider(Qt.Horizontal)
        self.loop_start_lab, self.loop_end_lab = QLabel(), QLabel()
        for sl in (self.loop_start, self.loop_end):
            sl.valueChanged.connect(self._loop_sliders)
        self.loop_blend = QSpinBox()
        self.loop_blend.setRange(1, 60)
        self.loop_blend.setValue(8)
        self.loop_blend.setSuffix(" frames")
        self.loop_blend.setToolTip("How many frames at the end are bent so the last pose meets the first")
        self.loop_blend.valueChanged.connect(self._loop_changed)
        self.strip = MatchStrip(self._strip_pick)
        self.loop_info = QLabel("")
        self.loop_info.setWordWrap(True)
        g.addWidget(self.loop_on, 0, 0, 1, 2)
        g.addWidget(QLabel("Suggested"), 1, 0)
        g.addWidget(self.loop_pick, 1, 1, 1, 2)
        g.addWidget(QLabel("Start"), 2, 0)
        g.addWidget(self.loop_start, 2, 1)
        g.addWidget(self.loop_start_lab, 2, 2)
        g.addWidget(QLabel("End"), 3, 0)
        g.addWidget(self.loop_end, 3, 1)
        g.addWidget(self.loop_end_lab, 3, 2)
        g.addWidget(self.strip, 4, 0, 1, 3)
        g.addWidget(QLabel("Seam blend"), 5, 0)
        g.addWidget(self.loop_blend, 5, 1)
        g.addWidget(self.loop_info, 6, 0, 1, 3)
        self.loop_costs = None
        self.loop_cands = []
        self._loop_busy = False
        self._loop_widgets_enabled(False)
        return box

    def _loop_widgets_enabled(self, on):
        for w in (self.loop_pick, self.loop_start, self.loop_end, self.loop_blend, self.strip):
            w.setEnabled(on)

    def _loop_key(self):
        it = self.files.currentItem()
        return (it.data(Qt.UserRole), self.sample_spin.value()) if it else None

    def _prepare_loops(self, canon):
        """Compute match costs + suggestions for the current sample."""
        fps = self.in_fps.value()
        costs = match_costs(canon, fps)
        self.loop_pose_err, self.loop_vel_err, self.loop_costs = costs
        self.loop_cands = suggest_loops(canon, fps, costs=costs)
        self._loop_busy = True
        n = len(canon)
        for sl in (self.loop_start, self.loop_end):
            sl.setRange(0, n - 1)
        self.loop_pick.clear()
        for k, c in enumerate(self.loop_cands):
            self.loop_pick.addItem(f"#{k + 1}  " + c.describe(fps))
        state = self.loop_state.get(self._loop_key())
        if state:
            self.loop_on.setChecked(state["on"])
            self.loop_start.setValue(state["start"])
            self.loop_end.setValue(state["end"])
            self.loop_blend.setValue(state["blend"])
        else:
            self.loop_on.setChecked(False)
            c = self.loop_cands[0] if self.loop_cands else None
            self.loop_start.setValue(c.start if c else 0)
            self.loop_end.setValue(c.end if c else n - 1)
            self.loop_blend.setValue(max(2, int(round(0.4 * fps))))
        self._loop_busy = False
        self._loop_widgets_enabled(self.loop_on.isChecked())
        self._update_loop_labels()

    def _loop_suggestion_picked(self, idx):
        if self._loop_busy or not (0 <= idx < len(self.loop_cands)):
            return
        c = self.loop_cands[idx]
        self._loop_busy = True
        self.loop_start.setValue(c.start)
        self.loop_end.setValue(c.end)
        self._loop_busy = False
        self._loop_changed()

    def _strip_pick(self, f, is_start):
        (self.loop_start if is_start else self.loop_end).setValue(f)

    def _loop_sliders(self, *_):
        if self._loop_busy:
            return
        min_gap = 4
        s, e = self.loop_start.value(), self.loop_end.value()
        if e - s < min_gap:
            self._loop_busy = True
            if self.sender() is self.loop_start:
                self.loop_end.setValue(min(s + min_gap, self.loop_end.maximum()))
                if self.loop_end.value() - s < min_gap:
                    self.loop_start.setValue(self.loop_end.value() - min_gap)
            else:
                self.loop_start.setValue(max(e - min_gap, 0))
                if e - self.loop_start.value() < min_gap:
                    self.loop_end.setValue(self.loop_start.value() + min_gap)
            self._loop_busy = False
        self._loop_changed()

    def _update_loop_labels(self):
        fps = self.in_fps.value()
        s, e = self.loop_start.value(), self.loop_end.value()
        self.loop_start_lab.setText(f"{s + 1:4d}  ({s / fps:5.2f} s)")
        self.loop_end_lab.setText(f"{e + 1:4d}  ({e / fps:5.2f} s)")
        self.strip.set_state(self.loop_costs, s, e)
        if self.loop_costs is not None:
            self.loop_info.setText(
                f"Loop length {(e - s) / fps:.2f} s ({e - s} frames). Before blending, the end "
                f"pose is {self.loop_pose_err[s, e] * 100:.1f} cm from the start pose and moves "
                f"{self.loop_vel_err[s, e]:.2f} m/s differently. Brighter green on the strip means a better end frame.")

    def _loop_changed(self, *_):
        if self._loop_busy:
            return
        self._loop_widgets_enabled(self.loop_on.isChecked())
        key = self._loop_key()
        if key:
            self.loop_state[key] = dict(on=self.loop_on.isChecked(), start=self.loop_start.value(),
                                        end=self.loop_end.value(), blend=self.loop_blend.value())
        self._update_loop_labels()
        self._show_preview()
        self._update_state()

    def loop_for(self, path, sample):
        st = self.loop_state.get((path, sample))
        if not st or not st["on"]:
            return None
        return (st["start"], st["end"], st["blend"])

    # ---- presets
    def _apply_in_preset(self, name):
        ic = PRESETS_IN.get(name)
        if ic is None:
            return
        self._busy_presets = True
        self.in_up.setCurrentText(ic.up)
        self.in_fwd.setCurrentText(ic.forward)
        self.in_hand.setCurrentText(ic.handedness)
        self.in_unit.setCurrentText(ic.unit)
        self.in_swap.setChecked(ic.swap_left_right)
        self.in_fps.setValue(ic.fps)
        self._busy_presets = False
        self.refresh_preview()

    def _in_changed(self, *_):
        if not self._busy_presets:
            self.in_preset.blockSignals(True)
            self.in_preset.setCurrentText("Custom")
            self.in_preset.blockSignals(False)
            self.refresh_preview()

    def _apply_out_preset(self, name):
        p = OUT_PRESETS.get(name)
        if not p:
            return
        self._busy_presets = True
        self.out_up.setCurrentText(p["up"])
        self.out_face.setCurrentText(p["facing"])
        self.out_unit.setCurrentText(p["unit"])
        self._busy_presets = False

    def _out_changed(self, *_):
        if not self._busy_presets:
            self.out_preset.blockSignals(True)
            self.out_preset.setCurrentText("Custom")
            self.out_preset.blockSignals(False)

    def _pick(self, edit):
        f, _ = QFileDialog.getOpenFileName(self, "Choose file", "", "NumPy (*.npy)")
        if f:
            edit.setText(f)
            self.refresh_preview()

    def _pick_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self.out_dir.setText(d)

    # ---- state -> dataclasses
    def input_convention(self):
        return InputConvention(self.in_up.currentText(), self.in_fwd.currentText(),
                               self.in_hand.currentText(), self.in_unit.currentText(),
                               self.in_swap.isChecked(), self.in_fps.value())

    def output_convention(self):
        fps = self.out_fps.currentText()
        root = {0: "full", 1: "in_place_xz", 2: "in_place_all"}[self.out_root.currentIndex()]
        return OutputConvention(self.out_up.currentText(), self.out_face.currentText(),
                                self.out_unit.currentText(), 0.0 if fps.startswith("keep") else float(fps),
                                self.out_euler.currentText(), self.out_fmt.currentText() == "binary", root)

    def solve_options(self):
        return SolveOptions(smooth_sigma=self.smooth.value(), symmetric=self.symm.isChecked(),
                            upright_spine=self.upright.isChecked())

    # ---- files
    def log_line(self, s):
        self.log.appendPlainText(s)

    def add_files(self, paths):
        new_items = []
        for p in paths:
            it = QListWidgetItem(os.path.basename(p))
            it.setData(Qt.UserRole, p)
            it.setToolTip(p)
            self.files.addItem(it)
            new_items.append(it)
        self.files.setCurrentItem(new_items[-1])
        self._sync_combo()
        if self.auto.isChecked():
            for it in new_items:
                self._convert_item(it, all_samples=True)

    def _select_item(self, cur, _prev):
        if cur is None:
            return
        path = cur.data(Qt.UserRole)
        try:
            self.current_src = load_motion(path)
            self.current_path = path
        except Exception as e:  # noqa: BLE001
            self.current_src = None
            self.current_canon = None
            self.log_line(f"✗ {os.path.basename(path)}: {e}")
            self.state_label.setText(f"Can't open {os.path.basename(path)}: {e}")
            self.preview.set_motion(None, 20)
            return
        self.file_combo.blockSignals(True)
        self.file_combo.setCurrentIndex(self.files.currentRow())
        self.file_combo.blockSignals(False)
        n = len(self.current_src.samples)
        self.sample_spin.blockSignals(True)
        self.sample_spin.setRange(0, n - 1)
        self.sample_spin.setValue(0)
        self.sample_spin.setEnabled(n > 1)
        self.sample_spin.blockSignals(False)
        self.refresh_preview()

    def refresh_preview(self):
        if self.current_src is None:
            return
        try:
            i = self.sample_spin.value()
            raw = source_joints(self.current_src, i, self.mean_edit.text(), self.std_edit.text())
            canon = self.input_convention().to_canonical(raw)
        except Exception as e:  # noqa: BLE001
            self.info.setText(f"Cannot preview: {e}")
            return
        self.current_canon = canon
        lab = self.current_src.labels[i] if self.current_src.labels else ""
        kind = "263-dim features" if self.current_src.kind == "features263" else "joint positions"
        self.info.setText(f"{os.path.basename(self.current_path)} — {kind}, {len(canon)} frames, "
                          f"{len(self.current_src.samples)} sample(s)" + (f"\nText: “{lab}”" if lab else ""))
        self._prepare_loops(canon)
        self._show_preview()
        self._update_state()

    def _show_preview(self):
        canon = self.current_canon
        if canon is None:
            return
        if self.loop_on.isChecked():
            canon = make_loop(canon, self.loop_start.value(), self.loop_end.value(),
                              self.loop_blend.value())
        self.preview.set_motion(canon, self.in_fps.value())
        self.slider.setRange(0, len(canon) - 1)
        if self.play_btn.isChecked():
            self.preview.play(False)

    def _slider_moved(self, v):
        self.preview.set_frame(v)

    def autodetect(self):
        if self.current_src is None:
            self.log_line("Load a file first.")
            return
        raw = source_joints(self.current_src, self.sample_spin.value(), self.mean_edit.text(),
                            self.std_edit.text())
        ic, note = guess_input_convention(raw)
        self._busy_presets = True
        self.in_up.setCurrentText(ic.up)
        self.in_fwd.setCurrentText(ic.forward)
        self.in_hand.setCurrentText(ic.handedness)
        self.in_unit.setCurrentText(ic.unit)
        self.in_swap.setChecked(False)
        self._busy_presets = False
        self._in_changed()
        self.log_line("Auto-detect: " + note + (
            "  (A left-handed result can also mean swapped left/right labels — check the "
            "preview: blue limbs should be on the character's left.)" if ic.handedness == "left" else ""))

    # ---- conversion
    def _job(self, path, sample, n):
        loop = self.loop_for(path, sample)
        base = os.path.splitext(os.path.basename(path))[0] + (f"_{sample}" if n > 1 else "") + (
            "_loop" if loop else "") + ".fbx"
        folder = self.out_dir.text().strip() or os.path.dirname(path)
        opts = self.solve_options()
        opts.loop = loop
        return Job(path, os.path.join(folder, base), sample, self.input_convention(),
                   self.output_convention(), opts,
                   self.mean_edit.text().strip(), self.std_edit.text().strip())

    def _convert_item(self, item, all_samples):
        path = item.data(Qt.UserRole)
        try:
            n = len(load_motion(path).samples)
        except Exception as e:  # noqa: BLE001
            self.log_line(f"✗ {os.path.basename(path)}: {e}")
            return
        samples = range(n) if all_samples else [self.sample_spin.value()]
        snap = self._settings_snapshot()
        for s in samples:
            t = _Task(self._job(path, s, n), item)
            key = (path, s)
            t.sig.done.connect(lambda it, res, key=key: self._done(it, res, key, snap))
            self.pool.start(t)

    def _done(self, item, result, key=None, snap=None):
        if isinstance(result, dict):
            item.setText("✓ " + os.path.basename(item.data(Qt.UserRole)))
            if key is not None:
                self.exported[key] = (snap, result["output"])
            self.log_line(f"✓ {result['output']}  ({result['frames']} frames @ {result['fps']:g} fps"
                          f"{', loop' if result.get('loop') else ''}, "
                          f"fit error {result['mean_error_cm']:.2f} cm avg / {result['max_error_cm']:.2f} cm max)")
        else:
            item.setText("✗ " + os.path.basename(item.data(Qt.UserRole)))
            self.log_line(f"✗ {item.data(Qt.UserRole)}: {result}")
            self.state_label.setText("Export failed: " + str(result).splitlines()[0])
        self._sync_combo()
        self._update_state()

    def convert_selected(self):
        it = self.files.currentItem()
        if it:
            self._convert_item(it, all_samples=False)

    def convert_all(self):
        for i in range(self.files.count()):
            self._convert_item(self.files.item(i), all_samples=True)


# ------------------------------------------------------------------ theme --
# Colours come from the preview itself: its charcoal ground, the blue/red
# limbs and the amber head, which is used once, for the main command.
THEME = """
QWidget { color: @text@; font-size: 13px; }
QMainWindow, #root { background: @bg@; }
#title { font-size: 22px; font-weight: 300; letter-spacing: 0.2px; color: @text@; }
#muted, #state { color: @muted@; }
#panel { background: @panel@; border-radius: 14px; }
#panelScroll, #panelScroll > QWidget > QWidget { background: transparent; border: none; }
QFrame#sectionBody { background: transparent; border: none; }
QToolButton#sectionHead { background: transparent; border: none; color: @muted@; font-weight: 500;
    font-size: 13px; letter-spacing: 0.3px; padding: 10px 0 6px 0; text-align: left; }
QToolButton#sectionHead:hover { color: @text@; background: transparent; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background: @field@; border: 1px solid transparent; border-radius: 8px; padding: 4px 8px;
    selection-background-color: @select@; }
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover { background: @field_hi@; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: #6b5a38; }
QComboBox QAbstractItemView { background: @field@; border: none; padding: 4px;
    selection-background-color: @select@; outline: none; }
QPushButton, QToolButton { background: @field@; border: none; border-radius: 8px; padding: 6px 14px; }
QPushButton:hover, QToolButton:hover { background: @field_hi@; }
QPushButton:checked { background: @field_hi@; }
QPushButton#primary { background: @gold@; color: @gold_ink@; font-weight: 600; font-size: 14px;
    letter-spacing: 0.3px; padding: 10px 18px; }
QPushButton#primary:hover { background: @gold_hi@; }
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled { color: @faint@; }
QCheckBox { spacing: 9px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid @faint@; border-radius: 4px; background: transparent; }
QCheckBox::indicator:hover { border-color: @muted@; }
QCheckBox::indicator:checked { background: @gold@; border-color: @gold@; image: url(@CHECK@); }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    width: 16px; border: none; background: transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(@UP@); width: 9px; height: 6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(@DOWN@); width: 9px; height: 6px; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow { image: url(@DOWN@); width: 9px; height: 6px; }
QSlider::groove:horizontal { height: 2px; background: @field_hi@; border-radius: 1px; }
QSlider::sub-page:horizontal { background: @muted@; border-radius: 1px; }
QSlider::handle:horizontal { background: @text@; width: 12px; height: 12px; margin: -5px 0; border-radius: 6px; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: @field_hi@; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QToolTip { background: @field@; color: @text@; border: none; padding: 6px; }
"""


def apply_theme(app):
    app.setStyle("Fusion")
    from PySide6.QtGui import QPalette
    pal = QPalette()
    for role, col in ((QPalette.Window, C["bg"]), (QPalette.Base, C["field"]),
                      (QPalette.AlternateBase, C["panel"]), (QPalette.Text, C["text"]),
                      (QPalette.WindowText, C["text"]), (QPalette.Button, C["field"]),
                      (QPalette.ButtonText, C["text"]), (QPalette.Highlight, C["select"]),
                      (QPalette.HighlightedText, C["text"]), (QPalette.ToolTipBase, C["field"]),
                      (QPalette.ToolTipText, C["text"]), (QPalette.PlaceholderText, C["faint"])):
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    sheet = THEME
    for key, path in _icon_images().items():
        sheet = sheet.replace(f"@{key}@", path)
    for key, col in C.items():
        sheet = sheet.replace(f"@{key}@", col)
    app.setStyleSheet(sheet)


def _icon_images():
    """Draw the small arrows and the check mark once and save them as PNGs.

    Style sheets only take these images from files, and drawing them here keeps
    the app free of bundled image resources."""
    import tempfile
    from PySide6.QtGui import QImage
    folder = os.path.join(tempfile.gettempdir(), "h3d2fbx-ui")
    os.makedirs(folder, exist_ok=True)
    paths = {}
    for name, size, colour, pts, filled in (
            ("UP", (9, 6), C["muted"], ((0.5, 5.5), (8.5, 5.5), (4.5, 0.5)), True),
            ("DOWN", (9, 6), C["muted"], ((0.5, 0.5), (8.5, 0.5), (4.5, 5.5)), True),
            ("CHECK", (14, 14), C["gold_ink"], ((3.5, 7.2), (6.0, 9.7), (10.5, 4.5)), False)):
        img = QImage(size[0] * 2, size[1] * 2, QImage.Format_ARGB32)
        img.fill(0)
        qp = QPainter(img)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.scale(2, 2)
        poly = QPolygonF([QPointF(x, y) for x, y in pts])
        if filled:
            qp.setPen(Qt.NoPen)
            qp.setBrush(QColor(colour))
            qp.drawPolygon(poly)
        else:
            qp.setPen(QPen(QColor(colour), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            qp.drawPolyline(poly)
        qp.end()
        path = os.path.join(folder, f"{name.lower()}.png")
        img.save(path)
        paths[name] = path.replace("\\", "/")
    return paths


def main():
    app = QApplication(sys.argv)
    apply_theme(app)
    w = MainWindow()
    w.show()
    for p in sys.argv[1:]:
        if os.path.exists(p):
            w.add_files([p])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
