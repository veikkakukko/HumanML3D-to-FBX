"""Finding and making seamless loops.

A loop is a frame range [start, end] whose last pose matches its first pose.
Poses are compared in the body's own heading frame (so walking forward and
turning do not count as a mismatch); the root's travel and turning stay as root
motion, which Unity carries across loop cycles.

Scoring a candidate pair (i, j):
    pose term      mean joint distance between pose i and pose j (metres)
    velocity term  mean difference of joint velocities (m/s) times 0.1 s,
                   so a loop also continues moving the same way
Candidates must be long enough and must actually move (activity measured over
0.3 s windows), so a motionless stretch never wins.
"""
from dataclasses import dataclass

import numpy as np

from .skeleton import PELVIS
from .solver import heading_frames


@dataclass
class LoopCandidate:
    start: int
    end: int
    pose_err: float      # metres
    vel_err: float       # metres / second
    score: float

    def describe(self, fps):
        return (f"frames {self.start + 1}–{self.end + 1}  ({(self.end - self.start) / fps:.2f} s)  "
                f"seam {self.pose_err * 100:.1f} cm")


def local_poses(P):
    """Joints in the heading frame, root XZ removed. (T,22,3)."""
    H = heading_frames(P)
    rel = P.copy()
    rel[..., 0] -= P[:, PELVIS:PELVIS + 1, 0]
    rel[..., 2] -= P[:, PELVIS:PELVIS + 1, 2]
    return np.einsum("tji,tkj->tki", H, rel)


def _velocity(L, fps):
    V = np.zeros_like(L)
    V[1:-1] = (L[2:] - L[:-2]) * fps / 2
    V[0] = (L[1] - L[0]) * fps
    V[-1] = (L[-1] - L[-2]) * fps
    return V


def match_costs(P, fps, vel_weight=0.1):
    """Pose and velocity mismatch for every frame pair: (T,T) arrays."""
    L = local_poses(P)
    V = _velocity(L, fps)
    T = len(L)
    pose = np.zeros((T, T))
    vel = np.zeros((T, T))
    for i in range(T):        # row by row keeps memory small
        pose[i] = np.linalg.norm(L - L[i], axis=-1).mean(-1)
        vel[i] = np.linalg.norm(V - V[i], axis=-1).mean(-1)
    return pose, vel, pose + vel_weight * vel


def activity(P, fps, window_s=0.3):
    """Per-frame movement (m/s): mean local joint speed plus root speed,
    averaged over a sliding window."""
    L = local_poses(P)
    sp = np.linalg.norm(_velocity(L, fps), axis=-1).mean(-1)
    root = P[:, PELVIS]
    rs = np.zeros(len(P))
    rs[1:] = np.linalg.norm(np.diff(root, axis=0), axis=-1) * fps
    rs[0] = rs[1] if len(rs) > 1 else 0
    a = sp + rs
    w = max(1, int(round(window_s * fps)))
    k = np.ones(w) / w
    return np.convolve(np.pad(a, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def suggest_loops(P, fps, min_seconds=0.6, max_count=6, costs=None):
    """Best loop ranges, best first."""
    T = len(P)
    pose, vel, total = costs if costs is not None else match_costs(P, fps)
    min_len = max(4, int(round(min_seconds * fps)))
    if T <= min_len + 1:
        return []
    act = activity(P, fps)
    cum = np.concatenate([[0], np.cumsum(act)])
    typical = max(np.median(act), 1e-6)
    i, j = np.triu_indices(T, k=min_len)
    seg_act = (cum[j + 1] - cum[i]) / (j - i + 1)
    ok = seg_act >= 0.35 * typical
    if not ok.any():
        ok[:] = True
    i, j = i[ok], j[ok]
    length = (j - i) / fps
    # small preference for longer loops: a 1 cm seam is worth ~1 s of extra length
    score = total[i, j] - 0.01 * np.minimum(length, 4.0)
    order = np.argsort(score)
    picked = []
    sep = max(3, int(round(0.25 * fps)))
    for k in order:
        a, b = int(i[k]), int(j[k])
        if any(abs(a - c.start) < sep and abs(b - c.end) < sep for c in picked):
            continue
        picked.append(LoopCandidate(a, b, float(pose[a, b]), float(vel[a, b]), float(score[k])))
        if len(picked) >= max_count:
            break
    return picked


def make_loop(P, start, end, blend_frames):
    """Crop P to [start, end] and bend the last `blend_frames` frames so that the
    final pose equals the first (in the heading frame). Root travel and turning are
    kept. Returns the new (N,22,3) joints; the first and last frame share a pose."""
    seg = np.asarray(P[start:end + 1], float).copy()
    N = len(seg)
    if N < 2:
        return seg
    H = heading_frames(seg)
    L = local_poses(seg)
    err = L[0] - L[-1]                            # what the end is missing
    B = int(np.clip(blend_frames, 1, N - 1))
    k = np.arange(N) - (N - 1 - B)
    w = np.clip(k / B, 0.0, 1.0)
    w = w * w * (3 - 2 * w)                       # smoothstep ramp, 0 -> 1 at the last frame
    L = L + w[:, None, None] * err[None]
    out = np.einsum("tij,tkj->tki", H, L)
    out[..., 0] += seg[:, PELVIS:PELVIS + 1, 0]
    out[..., 2] += seg[:, PELVIS:PELVIS + 1, 2]
    return out
