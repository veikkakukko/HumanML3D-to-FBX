"""Drag-and-drop desktop app.  Run:  python -m h3d2fbx.gui"""
import os
import sys
import traceback

import numpy as np
from PySide6.QtCore import Qt, QTimer, QPointF, QRectF, QObject, Signal, QRunnable, QThreadPool
from PySide6.QtGui import QPainter, QPen, QColor, QFont, QPolygonF
from PySide6.QtWidgets import (
    QApplication, QWidget, QMainWindow, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QComboBox, QCheckBox, QDoubleSpinBox, QPushButton, QFileDialog, QListWidget,
    QListWidgetItem, QGroupBox, QPlainTextEdit, QSlider, QSplitter, QSpinBox, QLineEdit,
    QFrame, QSizePolicy, QScrollArea, QToolButton)

from . import __version__
from .conventions import (InputConvention, OutputConvention, PRESETS_IN, AXES, UNITS,
                          guess_input_convention)
from .convert import Job, run, source_joints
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

    def set_motion(self, joints, fps):
        self.joints = joints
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

    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), QColor(28, 30, 36))
        w, h = self.width(), self.height()
        if self.joints is None:
            qp.setPen(QColor(150, 150, 160))
            qp.drawText(self.rect(), Qt.AlignCenter, "Preview appears here")
            return
        J = self.joints
        root = J[self.frame, 0] * np.array([1, 0, 1])
        height = max(float(np.ptp(J[..., 1])), 1.0)
        scale = 0.7 * min(w, h) / height
        center = (w / 2, h * 0.82)
        # floor grid around the character
        qp.setPen(QPen(QColor(60, 64, 74), 1))
        g = np.arange(-2, 2.01, 0.5)
        for v in g:
            a = self._project(np.array([[v, 0, -2], [v, 0, 2]]), center, scale)
            b = self._project(np.array([[-2, 0, v], [2, 0, v]]), center, scale)
            qp.drawLine(QPointF(*a[0]), QPointF(*a[1]))
            qp.drawLine(QPointF(*b[0]), QPointF(*b[1]))
        # world axes: +Z forward (green arrow), +X (character left) (orange)
        o = self._project(np.zeros(3), center, scale)
        for vec, col, lab in (((0, 0, 0.6), QColor(90, 200, 120), "+Z fwd"),
                              ((0.6, 0, 0), QColor(230, 150, 60), "+X left"),
                              ((0, 0.6, 0), QColor(120, 160, 240), "+Y up")):
            e = self._project(np.array(vec, float), center, scale)
            qp.setPen(QPen(col, 2))
            qp.drawLine(QPointF(*o), QPointF(*e))
            qp.drawText(QPointF(*e) + QPointF(4, -4), lab)
        pts = self._project(J[self.frame] - root, center, scale)
        for j in range(1, len(PARENTS)):
            col = QColor(90, 170, 255) if j in LEFT_JOINTS else (
                QColor(255, 110, 110) if j in RIGHT_JOINTS else QColor(235, 235, 235))
            qp.setPen(QPen(col, 4, Qt.SolidLine, Qt.RoundCap))
            qp.drawLine(QPointF(*pts[PARENTS[j]]), QPointF(*pts[j]))
        qp.setBrush(QColor(255, 220, 90))
        qp.setPen(Qt.NoPen)
        qp.drawEllipse(QPointF(*pts[15]), 7, 7)
        qp.setPen(QColor(200, 200, 210))
        qp.drawText(10, 20, f"frame {self.frame + 1}/{len(J)}   blue = left, red = right")
        qp.drawText(10, 38, "Character should stand up and face the green arrow at frame 1")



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
        self.setToolTip("Match with the loop start: green = good place to end the loop.\n"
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
        qp.fillRect(self.rect(), QColor(40, 42, 48))
        if self.costs is None:
            return
        row = self.costs[self.start]
        n = len(row)
        lo, hi = 0.0, max(np.percentile(row, 90), 1e-6)
        w = self.width() / n
        for j in range(n):
            t = float(np.clip((row[j] - lo) / (hi - lo), 0, 1)) ** 0.6
            col = QColor(int(60 + 190 * t), int(200 - 140 * t), 80)
            if not (self.start <= j <= self.end):
                col = col.darker(260)
            qp.fillRect(QRectF(j * w, 0, w + 1, self.height()), col)
        for f, colr in ((self.start, QColor(255, 255, 255)), (self.end, QColor(255, 215, 0))):
            qp.setPen(QPen(colr, 3))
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
        self.toggle.setStyleSheet("QToolButton { border: none; font-weight: bold; padding: 3px; text-align: left; }")
        self.body = QFrame()
        self.body.setFrameShape(QFrame.StyledPanel)
        self.body.setVisible(expanded)
        self.toggle.toggled.connect(self._toggled)
        lay.addWidget(self.toggle)
        lay.addWidget(self.body)

    def _toggled(self, on):
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        self.body.setVisible(on)

# ------------------------------------------------------------ drop zone --
class DropZone(QFrame):
    def __init__(self, on_files):
        super().__init__()
        self.on_files = on_files
        self.setAcceptDrops(True)
        self.setObjectName("drop")
        self.setMinimumHeight(56)
        self.setMaximumHeight(72)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        self.label = QLabel("Drop .npy / .npz motion files here, or click to browse")
        self.label.setAlignment(Qt.AlignCenter)
        f = QFont()
        f.setPointSize(13)
        self.label.setFont(f)
        lay.addWidget(self.label)
        self._style(False)

    def _style(self, hot):
        self.setStyleSheet(
            "#drop { border: 2px dashed %s; border-radius: 10px; background: %s; }"
            % (("#5aa0ff", "#1f2b3d") if hot else ("#777", "#24262c")))

    def mousePressEvent(self, e):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose motion files", "",
                                                "Motion (*.npy *.npz)")
        if files:
            self.on_files(files)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._style(True)

    def dragLeaveEvent(self, e):
        self._style(False)

    def dropEvent(self, e):
        self._style(False)
        files = [u.toLocalFile() for u in e.mimeData().urls()]
        files = [f for f in files if f.lower().endswith((".npy", ".npz"))]
        if files:
            self.on_files(files)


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
    c.addItems(list(items))
    if current is not None:
        c.setCurrentText(current)
    return c


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"HumanML3D → FBX  ({__version__})")
        self._fit_to_screen()
        self.pool = QThreadPool.globalInstance()
        self._busy_presets = False
        self.current_path = None
        self.current_src = None
        self.current_canon = None
        self.loop_state = {}

        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        main = QHBoxLayout()
        outer.addLayout(main, 1)

        # left column: drop + list + preview
        left = QVBoxLayout()
        self.drop = DropZone(self.add_files)
        left.addWidget(self.drop)
        self.files = QListWidget()
        self.files.setMaximumHeight(84)
        self.files.currentItemChanged.connect(self._select_item)
        left.addWidget(self.files)
        self.preview = Preview()
        left.addWidget(self.preview, 1)
        pr = QHBoxLayout()
        self.play_btn = QPushButton("Pause")
        self.play_btn.setCheckable(True)
        self.play_btn.toggled.connect(lambda on: (self.preview.play(not on),
                                                  self.play_btn.setText("Play" if on else "Pause")))
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        self.preview.on_frame = lambda f: (self.slider.blockSignals(True), self.slider.setValue(f),
                                           self.slider.blockSignals(False))
        self.sample_spin = QSpinBox()
        self.sample_spin.setPrefix("sample ")
        self.sample_spin.valueChanged.connect(lambda _: self.refresh_preview())
        pr.addWidget(self.play_btn)
        pr.addWidget(self.slider, 1)
        pr.addWidget(self.sample_spin)
        left.addLayout(pr)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        left.addWidget(self.info)
        lw = QWidget()
        lw.setLayout(left)

        # right column: settings
        right = QVBoxLayout()
        right.setContentsMargins(4, 4, 4, 4)
        right.addWidget(self._loop_box())
        right.addWidget(self._input_box())
        right.addWidget(self._output_box())
        right.addWidget(self._solve_box())
        right.addStretch(1)
        rw = QWidget()
        rw.setLayout(right)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(rw)
        scroll.setMinimumWidth(400)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        split = QSplitter()
        split.addWidget(lw)
        split.addWidget(scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        main.addWidget(split)
        bottom = QHBoxLayout()
        self.convert_btn = QPushButton("Convert selected")
        self.convert_btn.clicked.connect(self.convert_selected)
        self.convert_all_btn = QPushButton("Convert all")
        self.convert_all_btn.clicked.connect(self.convert_all)
        self.auto = QCheckBox("Convert immediately on drop")
        self.auto.setChecked(True)
        self.log_toggle = QToolButton()
        self.log_toggle.setText("Log")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setChecked(True)
        bottom.addWidget(self.convert_btn)
        bottom.addWidget(self.convert_all_btn)
        bottom.addWidget(self.auto)
        bottom.addStretch(1)
        bottom.addWidget(self.log_toggle)
        outer.addLayout(bottom)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFixedHeight(64)
        self.log_toggle.toggled.connect(self.log.setVisible)
        outer.addWidget(self.log)
        self._apply_in_preset(self.in_preset.currentText())
        self._apply_out_preset(self.out_preset.currentText())
        self.log_line("Ready. Default settings match HumanML3D data and a Unity Humanoid rig.")

    def _fit_to_screen(self):
        self.setMinimumSize(760, 520)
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
        box = Section("Source convention (how the .npy file is laid out)")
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
        self.detect_btn = QPushButton("Auto-detect from file")
        self.detect_btn.clicked.connect(self.autodetect)
        self.mean_edit, self.std_edit = QLineEdit(), QLineEdit()
        for e, what in ((self.mean_edit, "Mean.npy"), (self.std_edit, "Std.npy")):
            e.setPlaceholderText(f"{what} (only for normalised 263-dim features)")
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
        box = Section("FBX output")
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
        box = Section("Loop")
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
                f"{self.loop_vel_err[s, e]:.2f} m/s differently. Green on the strip = good end frames.")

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
            self.log_line(f"✗ {os.path.basename(path)}: {e}")
            return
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
        for s in samples:
            t = _Task(self._job(path, s, n), item)
            t.sig.done.connect(self._done)
            self.pool.start(t)

    def _done(self, item, result):
        if isinstance(result, dict):
            item.setText("✓ " + os.path.basename(item.data(Qt.UserRole)))
            self.log_line(f"✓ {result['output']}  ({result['frames']} frames @ {result['fps']:g} fps"
                          f"{', loop' if result.get('loop') else ''}, "
                          f"fit error {result['mean_error_cm']:.2f} cm avg / {result['max_error_cm']:.2f} cm max)")
        else:
            item.setText("✗ " + os.path.basename(item.data(Qt.UserRole)))
            self.log_line(f"✗ {item.data(Qt.UserRole)}: {result}")

    def convert_selected(self):
        it = self.files.currentItem()
        if it:
            self._convert_item(it, all_samples=False)

    def convert_all(self):
        for i in range(self.files.count()):
            self._convert_item(self.files.item(i), all_samples=True)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    w = MainWindow()
    w.show()
    for p in sys.argv[1:]:
        if os.path.exists(p):
            w.add_files([p])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
