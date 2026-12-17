"""Small rotation toolkit (NumPy only). Matrices act on column vectors."""
import numpy as np

EPS = 1e-9


def normalize(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, EPS)


def frame_from_axes(primary, secondary):
    """Orthonormal frame whose first axis is `primary` and whose second axis
    is `secondary` made orthogonal to it. Returns (..., 3, 3) with the axes as
    COLUMNS: [primary, secondary', primary x secondary']."""
    a = normalize(primary)
    b = secondary - np.sum(secondary * a, axis=-1, keepdims=True) * a
    b = normalize(b)
    c = np.cross(a, b)
    return np.stack([a, b, c], axis=-1)


def axis_angle_matrix(axis, angle):
    axis = normalize(np.asarray(axis, float))
    x, y, z = np.moveaxis(axis, -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    C = 1 - c
    m = np.stack([
        np.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s], -1),
        np.stack([y * x * C + z * s, c + y * y * C, y * z * C - x * s], -1),
        np.stack([z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1),
    ], -2)
    return m


def quat_rotate(q, v):
    """Rotate v by unit quaternion q = (w, x, y, z)."""
    w = q[..., :1]
    u = q[..., 1:]
    uv = np.cross(u, v)
    return v + 2.0 * (w * uv + np.cross(u, uv))


def quat_inv(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def matrix_to_quat(m):
    """(...,3,3) -> (...,4) (w,x,y,z), w >= 0."""
    m = np.asarray(m, float)
    shp = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(len(m)):
        r = m[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q *= np.where(q[:, :1] < 0, -1.0, 1.0)
    return normalize(q).reshape(shp + (4,))


def quat_to_matrix(q):
    q = normalize(np.asarray(q, float))
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def basic_rot(axis, angle):
    """Rotation about principal axis index 0/1/2 (vectorised over angle)."""
    angle = np.asarray(angle, float)
    c, s = np.cos(angle), np.sin(angle)
    o, z = np.ones_like(c), np.zeros_like(c)
    if axis == 0:
        rows = [[o, z, z], [z, c, -s], [z, s, c]]
    elif axis == 1:
        rows = [[c, z, s], [z, o, z], [-s, z, c]]
    else:
        rows = [[c, -s, z], [s, c, z], [z, z, o]]
    return np.stack([np.stack(r, -1) for r in rows], -2)


# Euler orders as used by FBX's RotationOrder enum. "XYZ" means X is applied
# first, then Y, then Z:  R = Rz @ Ry @ Rx.
EULER_ORDERS = ["XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX"]


def euler_to_matrix(angles, order="XYZ"):
    """angles (...,3) in radians, given per axis X,Y,Z (not per order)."""
    idx = ["XYZ".index(ch) for ch in order]
    r = basic_rot(idx[0], angles[..., idx[0]])
    r = basic_rot(idx[1], angles[..., idx[1]]) @ r
    r = basic_rot(idx[2], angles[..., idx[2]]) @ r
    return r


def matrix_to_euler(m, order="XYZ"):
    """Inverse of euler_to_matrix. Returns (...,3) radians indexed X,Y,Z."""
    i, j, k = ["XYZ".index(ch) for ch in order]
    parity = 1.0 if (i, j, k) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] else -1.0
    m = np.asarray(m, float)
    b = np.arcsin(np.clip(-parity * m[..., k, i], -1.0, 1.0))
    a = np.arctan2(parity * m[..., k, j], m[..., k, k])
    c = np.arctan2(parity * m[..., j, i], m[..., i, i])
    out = np.empty(m.shape[:-2] + (3,))
    out[..., i], out[..., j], out[..., k] = a, b, c
    return out


def unroll_euler(eul, order="XYZ"):
    """Make a (T,3) Euler track continuous: per frame pick, among the two
    equivalent solutions and their 2*pi shifts, the one nearest the previous
    frame. Avoids 360 degree pops in the curves."""
    i, j, k = ["XYZ".index(ch) for ch in order]
    out = eul.copy()
    for t in range(1, len(out)):
        prev = out[t - 1]
        cand1 = out[t].copy()
        cand2 = out[t].copy()
        cand2[i] += np.pi
        cand2[j] = np.pi - cand2[j]
        cand2[k] += np.pi
        best, best_d = None, None
        for c in (cand1, cand2):
            c = c + np.round((prev - c) / (2 * np.pi)) * 2 * np.pi
            d = np.sum((c - prev) ** 2)
            if best_d is None or d < best_d:
                best, best_d = c, d
        out[t] = best
    return out


def slerp(q0, q1, t):
    d = np.sum(q0 * q1, -1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1, 1))
    s = np.sin(th)
    small = s < 1e-6
    w0 = np.where(small, 1 - t, np.sin((1 - t) * th) / np.where(small, 1, s))
    w1 = np.where(small, t, np.sin(t * th) / np.where(small, 1, s))
    return normalize(w0 * q0 + w1 * q1)
