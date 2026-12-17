"""Turning joint positions into a rigged, rotation-animated skeleton.

The approach (own implementation, in the spirit of analytic "positions to
rotations" fitting):

1. Measure the performer: median bone lengths, left/right symmetrised.
2. Build a T-pose rest skeleton (arms out along the side axis, legs straight
   down) with those lengths. Torso, head and feet keep their measured shape.
   Every rest bone has an identity orientation, so a bone's animation curve is
   simply its rotation away from the T-pose.
3. For every joint, build an orthonormal frame from points that move with it:
   the bone direction plus a second, twist-defining direction (the hip line
   for the pelvis, the shoulder line for the chest, the elbow/knee hinge axis
   for arms and legs, ...). The same recipe applied to the rest pose gives the
   rest frame, so  global_rotation = frame_now @ frame_rest^T.
4. Hinge axes that become undefined when a limb is straight are blended
   towards a body-relative fallback and then towards the previous frame, so
   the twist never flips.
"""
from dataclasses import dataclass

import numpy as np

from .rotmath import normalize, frame_from_axes
from .skeleton import (PARENTS, MIRROR, JOINT_COUNT, PELVIS, L_HIP, R_HIP, SPINE1,
                       L_KNEE, R_KNEE, SPINE2, L_ANKLE, R_ANKLE, SPINE3, L_FOOT,
                       R_FOOT, NECK, L_COLLAR, R_COLLAR, HEAD, L_SHOULDER,
                       R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST)

LEAVES = [L_FOOT, R_FOOT, HEAD, L_WRIST, R_WRIST]


@dataclass
class SolveOptions:
    smooth_sigma: float = 0.0     # Gaussian smoothing of input joints, in frames
    symmetric: bool = False       # make the rest skeleton left/right symmetric (less exact)
    upright_spine: bool = False   # also make the rest head point straight up
    resample_fps: float = 0.0     # 0 = keep
    source_fps: float = 20.0
    loop: tuple = None            # (start_frame, end_frame, blend_frames) in source frames


@dataclass
class Solved:
    rest_offsets: np.ndarray   # (22,3) offset of each joint from its parent, canonical, metres
    rest_root: np.ndarray      # (3,) rest position of the pelvis
    local_rot: np.ndarray      # (T,22,3,3) local rotation of each bone
    root_pos: np.ndarray       # (T,3) pelvis position
    fps: float
    input_joints: np.ndarray   # (T,22,3) canonical joints that were fitted
    bone_lengths: np.ndarray


def gaussian_smooth(x, sigma):
    if sigma <= 0 or len(x) < 3:
        return x
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], r, 0), x, np.repeat(x[-1:], r, 0)], 0)
    out = np.zeros_like(x)
    for i, w in enumerate(k):
        out += w * pad[i:i + len(x)]
    return out


def resample_linear(x, src_fps, dst_fps, exact_end=False):
    """Linear resampling. exact_end=True stretches time by under half a frame so the
    last output frame lands exactly on the last input frame (keeps loops closed)."""
    if dst_fps <= 0 or abs(dst_fps - src_fps) < 1e-6 or len(x) < 2:
        return x, src_fps
    dur = (len(x) - 1) / src_fps
    n = int(round(dur * dst_fps)) + 1
    if exact_end:
        t = np.linspace(0, len(x) - 1, n)
    else:
        t = np.arange(n) / dst_fps * src_fps
    i0 = np.clip(np.floor(t).astype(int), 0, len(x) - 1)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    a = (t - i0).reshape((-1,) + (1,) * (x.ndim - 1))
    return x[i0] * (1 - a) + x[i1] * a, dst_fps


def heading_frames(P):
    """Yaw-only body frame per frame: columns [left, up, forward]."""
    across = (P[:, L_HIP] - P[:, R_HIP]) + (P[:, L_SHOULDER] - P[:, R_SHOULDER])
    across[:, 1] = 0
    left = normalize(across)
    up = np.broadcast_to(np.array([0.0, 1.0, 0.0]), left.shape)
    fwd = np.cross(left, up)
    return np.stack([left, up, fwd], -1)


def build_rest(P, opts: SolveOptions):
    T = len(P)
    lengths = np.zeros(JOINT_COUNT)
    for j in range(1, JOINT_COUNT):
        lengths[j] = np.median(np.linalg.norm(P[:, j] - P[:, PARENTS[j]], axis=-1))
    if opts.symmetric:
        lengths = 0.5 * (lengths + lengths[MIRROR])

    H = heading_frames(P)
    offsets = np.zeros((JOINT_COUNT, 3))
    # head and feet: measured in the yaw-only body frame
    for j in (HEAD, L_FOOT, R_FOOT):
        d = P[:, j] - P[:, PARENTS[j]]
        offsets[j] = np.median(np.einsum("tji,tj->ti", H, d), axis=0)
    # children of the pelvis and of the upper chest: measured in the parent's
    # own joint frame (mean, so the rest frame rebuilds exactly), then placed
    # with the parent standing perfectly upright.
    F = joint_frames(P)
    upright = {PELVIS: np.eye(3),                                     # [side, up, fwd]
               SPINE3: np.stack([[0, 1.0, 0], [1.0, 0, 0], [0, 0, -1.0]], -1)}  # [up, side, back]
    for parent, kids in ((PELVIS, (L_HIP, R_HIP, SPINE1)), (SPINE3, (NECK, L_COLLAR, R_COLLAR))):
        for j in kids:
            d = P[:, j] - P[:, parent]
            offsets[j] = upright[parent] @ np.mean(np.einsum("tji,tj->ti", F[:, parent], d), axis=0)
    if opts.symmetric:
        mirrored = offsets[MIRROR] * np.array([-1.0, 1.0, 1.0])
        offsets = 0.5 * (offsets + mirrored)
    # upright spine between pelvis and chest
    offsets[SPINE2] = offsets[SPINE3] = [0.0, 1.0, 0.0]
    if opts.upright_spine:
        offsets[HEAD] = [0.0, 1.0, 0.0]
    # T-pose limbs (left side is +X in the canonical frame)
    offsets[L_KNEE] = offsets[R_KNEE] = offsets[L_ANKLE] = offsets[R_ANKLE] = [0, -1, 0]
    offsets[L_SHOULDER] = offsets[L_ELBOW] = offsets[L_WRIST] = [1, 0, 0]
    offsets[R_SHOULDER] = offsets[R_ELBOW] = offsets[R_WRIST] = [-1, 0, 0]
    for j in range(1, JOINT_COUNT):
        offsets[j] = normalize(offsets[j]) * lengths[j]

    rest = rest_positions(offsets, np.zeros(3))
    floor = rest[:, 1].min()
    root = np.array([0.0, -floor, 0.0])
    return offsets, root, lengths


def rest_positions(offsets, root):
    pos = np.zeros((JOINT_COUNT, 3))
    pos[0] = root
    for j in range(1, JOINT_COUNT):
        pos[j] = pos[PARENTS[j]] + offsets[j]
    return pos


def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _hinge_normals(upper, lower, fallback):
    """Per-frame hinge axis for a two-bone limb, kept continuous in time.

    upper, lower: (T,3) bone vectors. fallback: (T,3) body-derived guess used
    when the limb is nearly straight."""
    T = len(upper)
    u = normalize(upper)
    bend = np.cross(u, normalize(lower))
    s = np.linalg.norm(bend, axis=-1)
    fb_strength = np.linalg.norm(fallback - np.sum(fallback * u, -1, keepdims=True) * u, axis=-1)
    wb = _smoothstep(s, 0.03, 0.20)
    wf = (1 - wb) * _smoothstep(fb_strength, 0.10, 0.40)
    bend_n = normalize(bend)
    fb_n = normalize(fallback)
    out = np.zeros((T, 3))
    prev = fb_n[0] if fb_strength[0] > 1e-3 else _any_perp(u[0])
    for t in range(T):
        wp = 1.0 - wb[t] - wf[t]
        n = wb[t] * bend_n[t] + wf[t] * fb_n[t] + wp * prev
        n = n - (n @ u[t]) * u[t]
        if np.linalg.norm(n) < 1e-6:
            n = prev - (prev @ u[t]) * u[t]
        if np.linalg.norm(n) < 1e-6:
            n = _any_perp(u[t])
        n = n / np.linalg.norm(n)
        out[t] = n
        prev = n
    return out


def _any_perp(v):
    a = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    return normalize(np.cross(v, a))


def joint_frames(P):
    """World-space orientation frame for every non-leaf joint. P: (T,22,3).
    Returns (T,22,3,3); leaves are filled with their parent's frame."""
    T = len(P)
    F = np.zeros((T, JOINT_COUNT, 3, 3))
    hip_side = P[:, L_HIP] - P[:, R_HIP]
    sh_side = P[:, L_COLLAR] - P[:, R_COLLAR]
    hip_side_n, sh_side_n = normalize(hip_side), normalize(sh_side)

    F[:, PELVIS] = frame_from_axes(hip_side, P[:, SPINE1] - P[:, PELVIS])
    F[:, SPINE1] = frame_from_axes(P[:, SPINE2] - P[:, SPINE1], 0.67 * hip_side_n + 0.33 * sh_side_n)
    F[:, SPINE2] = frame_from_axes(P[:, SPINE3] - P[:, SPINE2], 0.33 * hip_side_n + 0.67 * sh_side_n)
    F[:, SPINE3] = frame_from_axes(P[:, NECK] - P[:, SPINE3], sh_side_n)
    chest_up = F[:, SPINE3][..., 0]
    chest_side = F[:, SPINE3][..., 1]
    chest_fwd = -F[:, SPINE3][..., 2]      # up x side = backward, so negate
    F[:, NECK] = frame_from_axes(P[:, HEAD] - P[:, NECK], chest_side)
    F[:, L_COLLAR] = frame_from_axes(P[:, L_SHOULDER] - P[:, L_COLLAR], chest_up)
    F[:, R_COLLAR] = frame_from_axes(P[:, R_SHOULDER] - P[:, R_COLLAR], chest_up)

    for sh, el, wr in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
        upper = P[:, el] - P[:, sh]
        lower = P[:, wr] - P[:, el]
        fb = np.cross(normalize(upper), chest_fwd)
        n = _hinge_normals(upper, lower, fb)
        F[:, sh] = frame_from_axes(upper, n)
        F[:, el] = frame_from_axes(lower, n)

    for hp, kn, an, ft in ((L_HIP, L_KNEE, L_ANKLE, L_FOOT), (R_HIP, R_KNEE, R_ANKLE, R_FOOT)):
        thigh = P[:, kn] - P[:, hp]
        shin = P[:, an] - P[:, kn]
        foot = P[:, ft] - P[:, an]
        fb = np.cross(normalize(foot), normalize(thigh))
        n = _hinge_normals(thigh, shin, fb)
        F[:, hp] = frame_from_axes(thigh, n)
        F[:, kn] = frame_from_axes(shin, n)
        F[:, an] = frame_from_axes(foot, n)

    for leaf in LEAVES:
        F[:, leaf] = F[:, PARENTS[leaf]]
    return F


def solve(joints_canonical, opts: SolveOptions = SolveOptions()):
    P = np.asarray(joints_canonical, float)
    fps = opts.source_fps
    P = gaussian_smooth(P, opts.smooth_sigma)
    if opts.loop:
        from .loop import make_loop
        start, end, blend = opts.loop
        P = make_loop(P, int(start), int(end), int(blend))
    P, fps = resample_linear(P, fps, opts.resample_fps, exact_end=bool(opts.loop))

    offsets, rest_root, lengths = build_rest(P, opts)
    rest = rest_positions(offsets, rest_root)
    F_rest = joint_frames(rest[None])[0]
    F = joint_frames(P)
    G = F @ np.swapaxes(F_rest, -1, -2)[None]                 # global rotations
    # leaves: rest frame copied from parent too, so G_leaf == G_parent
    local = np.empty_like(G)
    local[:, 0] = G[:, 0]
    for j in range(1, JOINT_COUNT):
        local[:, j] = np.swapaxes(G[:, PARENTS[j]], -1, -2) @ G[:, j]
    if opts.loop and len(local) > 1:
        # same body pose on the first and last frame (hinge twists can differ by
        # history when a limb is straight); the root keeps its own rotation
        local[-1, 1:] = local[0, 1:]
    return Solved(offsets, rest_root, local, P[:, PELVIS].copy(), fps, P, lengths)


def forward_kinematics(local_rot, root_pos, offsets):
    T = len(local_rot)
    G = np.zeros((T, JOINT_COUNT, 3, 3))
    pos = np.zeros((T, JOINT_COUNT, 3))
    G[:, 0] = local_rot[:, 0]
    pos[:, 0] = root_pos
    for j in range(1, JOINT_COUNT):
        p = PARENTS[j]
        G[:, j] = G[:, p] @ local_rot[:, j]
        pos[:, j] = pos[:, p] + G[:, p] @ offsets[j]
    return pos


def fit_error(s: Solved):
    """Mean / max distance (metres) between fitted skeleton and input joints."""
    pos = forward_kinematics(s.local_rot, s.root_pos, s.rest_offsets)
    d = np.linalg.norm(pos - s.input_joints, axis=-1)
    return float(d.mean()), float(d.max())
