"""Procedural demo motion (own synthetic data, free of any dataset licence).
Produces a HumanML3D-convention joint array: (T,22,3), Y-up, faces +Z, metres."""
import numpy as np

from .rotmath import axis_angle_matrix
from .solver import forward_kinematics

# Own, hand-made body proportions (metres), offsets from the parent joint.
_OFFSETS = np.array([
    [0, 0, 0], [0.06, -0.08, -0.01], [-0.06, -0.08, -0.01], [0, 0.11, -0.02],
    [0, -0.39, 0], [0, -0.39, 0], [0, 0.13, 0.01], [0, -0.41, 0], [0, -0.41, 0],
    [0, 0.06, 0.02], [0, -0.06, 0.13], [0, -0.06, 0.13], [0, 0.21, -0.02],
    [0.08, 0.11, -0.01], [-0.08, 0.11, -0.01], [0, 0.09, 0.05], [0.12, 0, 0],
    [-0.12, 0, 0], [0.26, 0, 0], [-0.26, 0, 0], [0.25, 0, 0], [-0.25, 0, 0]], float)


def walk_cycle(seconds=4.0, fps=20.0, turn_deg=60.0):
    T = int(seconds * fps)
    t = np.arange(T) / fps
    ph = 2 * np.pi * t / 1.1                      # ~1.1 s per stride
    R = np.tile(np.eye(3), (T, 22, 1, 1))
    X, Y, Z = np.eye(3)
    yaw = np.radians(turn_deg) * t / seconds
    R[:, 0] = axis_angle_matrix(np.broadcast_to(Y, (T, 3)), yaw) @ axis_angle_matrix(
        np.broadcast_to(Y, (T, 3)), 0.08 * np.sin(ph))
    for side, s in ((1, 1), (2, -1)):             # hips
        swing = 0.45 * np.sin(ph + (0 if s > 0 else np.pi))
        R[:, side] = axis_angle_matrix(np.broadcast_to(X, (T, 3)), -swing)
    for knee, s in ((4, 1), (5, -1)):
        bend = 0.35 + 0.35 * np.sin(ph + (0.0 if s > 0 else np.pi) + 1.2)
        R[:, knee] = axis_angle_matrix(np.broadcast_to(X, (T, 3)), np.maximum(bend, 0.05))
    for ankle, s in ((7, 1), (8, -1)):
        R[:, ankle] = axis_angle_matrix(np.broadcast_to(X, (T, 3)), -0.15 * np.sin(ph + (0 if s > 0 else np.pi)))
    R[:, 9] = axis_angle_matrix(np.broadcast_to(Y, (T, 3)), -0.15 * np.sin(ph))
    for sh, el, s in ((16, 18, 1), (17, 19, -1)):
        down = axis_angle_matrix(np.broadcast_to(Z, (T, 3)), np.full(T, -s * 1.25))
        sw = axis_angle_matrix(np.broadcast_to(X, (T, 3)), 0.4 * np.sin(ph + (np.pi if s > 0 else 0)))
        R[:, sh] = sw @ down
        R[:, el] = axis_angle_matrix(np.broadcast_to(Y, (T, 3)), np.full(T, -s * 0.5) - s * 0.2 * (1 + np.sin(ph)))
    fwd = np.stack([np.sin(yaw), np.zeros(T), np.cos(yaw)], -1)
    root = np.cumsum(fwd * 1.3 / fps, axis=0)
    root[:, 1] = 0.93 + 0.02 * np.cos(2 * ph)
    return forward_kinematics(R, root, _OFFSETS)
