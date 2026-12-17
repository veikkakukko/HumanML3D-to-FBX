"""Coordinate conventions.

Internally the converter works in one canonical frame:
    right-handed, +Y up, the character initially faces +Z, its LEFT side is +X,
    lengths in metres.
That is exactly the HumanML3D convention, so HumanML3D data needs no change.

`InputConvention` describes how the *source file* is laid out and builds the
matrix that maps it into the canonical frame. `OutputConvention` describes the
FBX file that is written.
"""
from dataclasses import dataclass, asdict

import numpy as np

from .skeleton import MIRROR, PELVIS, L_HIP, R_HIP, L_ANKLE, R_ANKLE, L_FOOT, R_FOOT, HEAD

AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
        "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "ft": 0.3048}


@dataclass
class InputConvention:
    up: str = "+Y"            # which source axis points up
    forward: str = "+Z"       # which source axis the character faces (frame 0)
    handedness: str = "right"  # "right" or "left" handed source coordinates
    unit: str = "m"
    swap_left_right: bool = False   # source labels left/right joints the other way
    fps: float = 20.0

    def matrix(self):
        u = np.array(AXES[self.up], float)
        f = np.array(AXES[self.forward], float)
        if abs(u @ f) > 0.5:
            raise ValueError("Up and forward axes must be different axes.")
        left = np.cross(u, f)
        if self.handedness == "left":
            left = -left
        # rows: canonical X (left), Y (up), Z (forward) in source coordinates
        return np.stack([left, u, f])

    def to_canonical(self, joints):
        out = joints @ self.matrix().T * UNITS[self.unit]
        if self.swap_left_right:
            out = out[:, MIRROR]
        return out

    def to_dict(self):
        return asdict(self)


PRESETS_IN = {
    "HumanML3D / MDM / MoMask (Y-up, faces +Z, metres, 20 fps)":
        InputConvention("+Y", "+Z", "right", "m", False, 20.0),
    "KIT-ML style joints (Y-up, faces +Z, millimetres, 12.5 fps)":
        InputConvention("+Y", "+Z", "right", "mm", False, 12.5),
    "Z-up world, e.g. raw AMASS (metres; use Auto-detect for facing)":
        InputConvention("+Z", "+Y", "right", "m", False, 30.0),
    "Unity world (Y-up, faces +Z, left-handed, metres)":
        InputConvention("+Y", "+Z", "left", "m", False, 30.0),
}


@dataclass
class OutputConvention:
    up: str = "Y"              # "Y" (Unity, Maya) or "Z" (Blender, 3ds Max)
    facing: str = "+Z"         # direction the character faces in the file at frame 0
    unit: str = "cm"           # "cm" (FBX default, Unity scales by 0.01) or "m"
    fps: float = 0.0           # 0 = keep source frame rate
    euler_order: str = "XYZ"
    binary: bool = True
    root_motion: str = "full"  # "full", "in_place_xz", "in_place_all"

    def to_dict(self):
        return asdict(self)


def output_matrix(oc: OutputConvention):
    """Canonical (Y-up, faces +Z) -> output file coordinates."""
    # first turn the character to the requested facing about +Y
    yaw = {"+Z": 0.0, "-Z": np.pi, "+X": np.pi / 2, "-X": -np.pi / 2}[oc.facing]
    c, s = np.cos(yaw), np.sin(yaw)
    ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    if oc.up == "Y":
        axis = np.eye(3)
    else:   # Z-up right-handed: x->x, y->z, z->-y
        axis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    return axis @ ry


def guess_input_convention(joints_raw):
    """Look at raw joints and suggest up / forward / handedness.

    up: average pelvis->head direction.
    forward: direction the feet point (ankle->toe), which does not depend on
             left/right labels.
    handedness: whether the labelled left hip lies where a right-handed frame
             says 'left' should be. A mismatch means either a left-handed file
             or swapped left/right labels; those two look identical in the data,
             so the GUI lets the user pick.
    Returns (InputConvention, confidence_text).
    """
    j = np.asarray(joints_raw, float)
    up_v = np.mean(j[:, HEAD] - j[:, PELVIS], axis=0)
    up_i = int(np.argmax(np.abs(up_v)))
    up_s = "+" if up_v[up_i] > 0 else "-"
    up = up_s + "XYZ"[up_i]
    uvec = np.array(AXES[up], float)
    k = min(len(j), 10)
    foot = np.mean(j[:k, [L_FOOT, R_FOOT]] - j[:k, [L_ANKLE, R_ANKLE]], axis=(0, 1))
    foot -= uvec * (foot @ uvec)
    cand = [a for a in AXES if abs(np.array(AXES[a]) @ uvec) < 0.5]
    fwd = max(cand, key=lambda a: np.array(AXES[a]) @ foot)
    lvec = np.cross(uvec, np.array(AXES[fwd], float))
    side = np.mean(j[:k, L_HIP] - j[:k, R_HIP], axis=0) @ lvec
    hand = "right" if side > 0 else "left"
    scale = np.median(np.linalg.norm(j[:, HEAD] - j[:, PELVIS], axis=-1))
    unit = "m"
    for name, f in (("m", 1.0), ("cm", 0.01), ("mm", 0.001)):
        if 0.3 < scale * f < 1.2:
            unit = name
            break
    note = (f"Up {up}, facing {fwd} (from the feet), "
            f"{'right' if hand == 'right' else 'LEFT'}-handed labels, units look like {unit}.")
    return InputConvention(up, fwd, hand, unit), note
