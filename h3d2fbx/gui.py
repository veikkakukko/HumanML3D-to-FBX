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
        self.drop_hint = False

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

    def paintEvent(self, _):
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.fillRect(self.rect(), QColor(17, 19, 22))
        w, h = self.width(), self.height()
        if self.drop_hint:
            qp.setPen(QPen(QColor(240, 179, 74), 2, Qt.DashLine))
            qp.drawRoundedRect(QRectF(self.rect()).adjusted(6, 6, -6, -6), 10, 10)
        if self.joints is None:
            qp.setPen(QColor(200, 203, 210))
            f = qp.font()
            f.setPointSizeF(f.pointSizeF() * 1.35)
            qp.setFont(f)
            qp.drawText(self.rect().adjusted(0, -24, 0, -24), Qt.AlignCenter,
                        "Drop a .npy or .npz motion file anywhere in this window")
            f.setPointSizeF(f.pointSizeF() / 1.35)
            qp.setFont(f)
            qp.setPen(QColor(140, 146, 156))
            qp.drawText(self.rect().adjusted(0, 24, 0, 24), Qt.AlignCenter,
                        "HumanML3D joints, 263-dim features or MDM results")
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
        qp.setPen(QColor(160, 166, 176))
        qp.drawText(12, 22, f"Frame {self.frame + 1} of {len(J)}")
        qp.drawText(12, h - 12, "Blue is the left side. At frame 1 the figure should stand and face the green arrow. Drag to orbit.")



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
        qp.fillRect(self.rect(), QColor(34, 37, 43))
        if self.costs is None:
            return
        row = self.costs[self.start]
        n = len(row)
        lo, hi = 0.0, max(np.percentile(row, 90), 1e-6)
        w = self.width() / n
        for j in range(n):
            t = 1.0 - float(np.clip((row[j] - lo) / (hi - lo), 0, 1)) ** 0.6   # 1 = good match
            col = QColor(int(44 + 46 * t), int(48 + 150 * t), int(56 + 64 * t))
            if not (self.start <= j <= self.end):
                col = col.darker(220)
            qp.fillRect(QRectF(j * w, 0, w + 1, self.height()), col)
        for f, colr in ((self.start, QColor(232, 233, 236)), (self.end, QColor(240, 179, 74))):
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
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(10)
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
        pr.addWidget(self.play_btn)
        pr.addWidget(self.slider, 1)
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
        pl.setContentsMargins(10, 8, 10, 8)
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
        self.convert_btn.setMinimumHeight(38)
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
QWidget { color: #e8e9ec; font-size: 13px; }
QMainWindow, #root { background: #17191d; }
#title { font-size: 19px; font-weight: 600; letter-spacing: -0.3px; }
#muted, #state { color: #9aa1ac; }
#panel { background: #22252b; border-radius: 10px; }
#panelScroll, #panelScroll > QWidget > QWidget { background: transparent; }
QFrame#sectionBody { background: transparent; border: none; }
QToolButton#sectionHead { border: none; color: #e8e9ec; font-weight: 600; padding: 6px 2px; text-align: left; }
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QPlainTextEdit {
    background: #1a1c21; border: 1px solid #343842; border-radius: 6px; padding: 3px 6px;
    selection-background-color: #3a5f8f; }
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus { border-color: #5b8fd6; }
QComboBox QAbstractItemView { background: #1f2227; border: 1px solid #343842; }
QPushButton, QToolButton { background: #2c3038; border: 1px solid #3a3f49; border-radius: 6px; padding: 5px 12px; }
QPushButton:hover, QToolButton:hover { background: #343944; }
QPushButton:checked { background: #343944; }
QPushButton#primary { background: #f0b34a; color: #1b1a17; border: none; font-weight: 600; font-size: 14px; }
QPushButton#primary:hover { background: #f5c266; }
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled { color: #6b717c; }
QCheckBox { spacing: 8px; }
QCheckBox::indicator { width: 15px; height: 15px; border: 1px solid #5a606b; border-radius: 4px; background: #1a1c21; }
QCheckBox::indicator:checked { background: #5b8fd6; border-color: #5b8fd6; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    width: 16px; border: none; background: transparent; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(@UP@); width: 9px; height: 6px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(@DOWN@); width: 9px; height: 6px; }
QComboBox::drop-down { border: none; width: 20px; }
QComboBox::down-arrow { image: url(@DOWN@); width: 9px; height: 6px; }
QSlider::groove:horizontal { height: 4px; background: #343842; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #5b8fd6; border-radius: 2px; }
QSlider::handle:horizontal { background: #e8e9ec; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QScrollBar:vertical { background: transparent; width: 10px; }
QScrollBar::handle:vertical { background: #3a3f49; border-radius: 5px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
"""


def apply_theme(app):
    app.setStyle("Fusion")
    from PySide6.QtGui import QPalette
    pal = QPalette()
    for role, col in ((QPalette.Window, "#17191d"), (QPalette.Base, "#1a1c21"),
                      (QPalette.AlternateBase, "#22252b"), (QPalette.Text, "#e8e9ec"),
                      (QPalette.WindowText, "#e8e9ec"), (QPalette.Button, "#2c3038"),
                      (QPalette.ButtonText, "#e8e9ec"), (QPalette.Highlight, "#3a5f8f"),
                      (QPalette.HighlightedText, "#ffffff"), (QPalette.ToolTipBase, "#22252b"),
                      (QPalette.ToolTipText, "#e8e9ec"), (QPalette.PlaceholderText, "#7d8490")):
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    up, down = _arrow_images()
    app.setStyleSheet(THEME.replace("@UP@", up).replace("@DOWN@", down))


def _arrow_images():
    """Draw the small spin/combo arrows once and save them as PNGs.

    Style sheets only take arrow images from files, and drawing them here keeps
    the app free of bundled image resources."""
    import tempfile
    from PySide6.QtGui import QImage, QPolygonF
    from PySide6.QtCore import QPointF
    folder = os.path.join(tempfile.gettempdir(), "h3d2fbx-ui")
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name, pts in (("up", ((0.5, 5.5), (8.5, 5.5), (4.5, 0.5))),
                      ("down", ((0.5, 0.5), (8.5, 0.5), (4.5, 5.5)))):
        img = QImage(18, 12, QImage.Format_ARGB32)
        img.fill(0)
        qp = QPainter(img)
        qp.setRenderHint(QPainter.Antialiasing)
        qp.scale(2, 2)
        qp.setPen(Qt.NoPen)
        qp.setBrush(QColor("#aab0ba"))
        qp.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))
        qp.end()
        path = os.path.join(folder, f"arrow_{name}.png")
        img.save(path)
        paths.append(path.replace("\\", "/"))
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
