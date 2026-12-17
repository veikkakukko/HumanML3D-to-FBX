"""A simple mannequin built from the 22 joint positions, for the preview.

The body is a set of tapered capsules (two radii joined by a cone) hung on the
bones, plus a head sphere. It is made here from a few hand-picked radii in
metres, so it needs no body model or mesh asset. Radii scale with the
skeleton's height, so children and giants keep the same proportions.
"""
import numpy as np

# (from joint, to joint, radius at start, radius at end, side) in metres for a
# 1.7 m figure. Side: 0 centre, 1 left, 2 right. Joint ids follow skeleton.py.
_BODY = [
    (1, 2, 0.085, 0.085, 0),       # hips
    (0, 3, 0.095, 0.100, 0),       # lower back
    (3, 6, 0.100, 0.108, 0),
    (6, 9, 0.108, 0.112, 0),       # chest
    (13, 14, 0.070, 0.070, 0),     # shoulder line
    (9, 12, 0.080, 0.050, 0),
    (12, 15, 0.045, 0.042, 0),     # neck
    (13, 16, 0.055, 0.050, 1), (14, 17, 0.055, 0.050, 2),
    (16, 18, 0.048, 0.039, 1), (17, 19, 0.048, 0.039, 2),     # upper arms
    (18, 20, 0.038, 0.029, 1), (19, 21, 0.038, 0.029, 2),     # forearms
    (1, 4, 0.080, 0.054, 1), (2, 5, 0.080, 0.054, 2),         # thighs
    (4, 7, 0.051, 0.037, 1), (5, 8, 0.051, 0.037, 2),         # shins
    (7, 10, 0.040, 0.030, 1), (8, 11, 0.040, 0.030, 2),       # feet
]
NECK_PART = 6          # index of the neck in _BODY (drawn behind the head)
_HAND = 0.085          # hand length past the wrist
_HEAD_R = 0.098
_HEAD_UP = 0.075       # head centre above the head joint, along the neck


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def figure_parts(j, height):
    """Capsules for one pose.

    j: (22, 3) joint positions, Y up. Returns a list of (a, b, ra, rb, side)
    with a, b 3-vectors; spheres have a == b."""
    k = height / 1.7 if height > 0.3 else 1.0
    parts = [(j[a], j[b], ra * k, rb * k, s) for a, b, ra, rb, s in _BODY]
    for wrist, elbow, side in ((20, 18, 1), (21, 19, 2)):
        d = _unit(j[wrist] - j[elbow])
        parts.append((j[wrist], j[wrist] + d * _HAND * k, 0.031 * k, 0.024 * k, side))
    up = _unit(j[15] - j[12])
    centre = j[15] + up * _HEAD_UP * k
    across = j[13] - j[14]                       # character's right -> left
    fwd = _unit(np.cross(across, up))
    # head group, always last and in this order: jaw, skull, nose. The jaw and
    # nose show which way the head faces.
    jaw = centre + fwd * 0.045 * k - up * 0.055 * k
    parts.append((centre, jaw, 0.085 * k, 0.062 * k, 0))
    parts.append((centre, centre, _HEAD_R * k, _HEAD_R * k, 0))
    nose = centre + fwd * 0.098 * k - up * 0.02 * k
    parts.append((nose, nose, 0.026 * k, 0.026 * k, 0))
    return parts
