"""Core tests (pure NumPy). Run: python -m pytest tests/test_core.py  or  python tests/test_core.py"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from h3d2fbx.loader import decode_features263, load_motion, LoadError
from h3d2fbx.rotmath import quat_rotate, euler_to_matrix, matrix_to_euler, EULER_ORDERS, unroll_euler
from h3d2fbx.conventions import guess_input_convention, InputConvention
from h3d2fbx.solver import solve, fit_error, SolveOptions

HERE = os.path.dirname(os.path.abspath(__file__))
WALK = os.path.join(HERE, "data", "sample_walk_joints.npy")


def encode_features263(P):
    """Test-only encoder: joints (T,22,3) -> 263-dim features (T-1 rows), following
    the published layout (rotation / velocity / contact parts zero-filled)."""
    across = (P[:, 2] - P[:, 1]) + (P[:, 17] - P[:, 16])
    across = across / np.linalg.norm(across, axis=-1, keepdims=True)
    fwd = np.cross(np.array([0, 1.0, 0]), across)
    ang = np.arctan2(fwd[:, 0], fwd[:, 2])           # heading angle about +Y
    half = -ang / 2                                   # q rotates heading onto +Z
    q = np.stack([np.cos(half), 0 * half, np.sin(half), 0 * half], -1)
    T = len(P)
    feat = np.zeros((T - 1, 263))
    rq = q[1:]
    rvel = half[1:] - half[:-1]
    feat[:, 0] = rvel
    vel = quat_rotate(rq, P[1:, 0] - P[:-1, 0])
    feat[:, 1:3] = vel[:, [0, 2]]
    feat[:, 3] = P[:-1, 0, 1]
    loc = P[:-1].copy()
    loc[..., 0] -= loc[:, :1, 0]
    loc[..., 2] -= loc[:, :1, 2]
    loc = quat_rotate(np.repeat(q[:-1, None], 22, 1), loc)
    feat[:, 4:67] = loc[:, 1:].reshape(T - 1, -1)
    return feat, q


def test_features_roundtrip():
    P = np.load(WALK).astype(float)
    feat, q = encode_features263(P)
    # the decoder assumes frame 0 faces +Z (as HumanML3D guarantees): rotate P so it does
    from h3d2fbx.rotmath import quat_inv
    P0 = quat_rotate(np.repeat(q[:1, None], 22, 1).repeat(len(P), 0), P)
    P0[..., [0, 2]] -= P0[:1, :1, [0, 2]]
    rec = decode_features263(feat)
    err = np.abs(rec - P0[:-1]).max()
    assert err < 1e-4, err


def test_euler_roundtrip():
    rng = np.random.default_rng(1)
    for o in EULER_ORDERS:
        a = rng.uniform(-1.5, 1.5, (50, 3))
        assert np.abs(matrix_to_euler(euler_to_matrix(a, o), o) - a).max() < 1e-9
        m = euler_to_matrix(np.cumsum(rng.normal(0, .3, (200, 3)), 0), o)
        e = unroll_euler(matrix_to_euler(m, o), o)
        assert np.abs(euler_to_matrix(e, o) - m).max() < 1e-9
        assert np.abs(np.diff(e, axis=0)).max() < np.pi


def test_solver_fit():
    P = np.load(WALK).astype(float)
    s = solve(P, SolveOptions())
    mean, mx = fit_error(s)
    assert mean < 0.005 and mx < 0.04, (mean, mx)


def test_guess_convention():
    P = np.load(WALK).astype(float)
    ic, _ = guess_input_convention(P)
    assert (ic.up, ic.forward, ic.handedness, ic.unit) == ("+Y", "+Z", "right", "m")
    src = InputConvention("+Z", "-Y", "left", "cm")
    raw = P @ np.linalg.inv(src.matrix()).T / 0.01
    ic, _ = guess_input_convention(raw)
    assert (ic.up, ic.forward, ic.handedness, ic.unit) == ("+Z", "-Y", "left", "cm")


def test_loader_shapes_and_pickle_safety():
    P = np.load(WALK).astype(np.float32)
    d = tempfile.mkdtemp()
    for name, arr in {"a": P, "b": P.transpose(1, 2, 0), "c": P.reshape(len(P), -1),
                      "d": P.transpose(1, 2, 0)[None].repeat(3, 0)}.items():
        np.save(os.path.join(d, name), arr)
        src = load_motion(os.path.join(d, name + ".npy"))
        assert np.allclose(src.samples[0], P)
    np.save(os.path.join(d, "mdm"), {"motion": P.transpose(1, 2, 0)[None], "lengths": np.array([50]),
                                     "text": ["a person walks"]}, allow_pickle=True)
    src = load_motion(os.path.join(d, "mdm.npy"))
    assert len(src.samples[0]) == 50 and src.labels == ["a person walks"]

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    np.save(os.path.join(d, "evil"), np.array(Evil(), dtype=object), allow_pickle=True)
    try:
        load_motion(os.path.join(d, "evil.npy"))
        raise AssertionError("malicious pickle was loaded")
    except LoadError:
        pass


def test_loops():
    from h3d2fbx.loop import suggest_loops, make_loop, local_poses
    P = np.load(WALK).astype(float)
    c = suggest_loops(P, 20.0)
    assert c, "no loop found"
    # synthetic stride is 1.1 s: best loops are whole numbers of strides
    stride = 1.1 * 20
    assert min(abs((c[0].end - c[0].start) / stride - k) for k in (1, 2, 3)) < 0.1
    Q = make_loop(P, c[0].start, c[0].end, 8)
    L = local_poses(Q)
    assert np.abs(L[0] - L[-1]).max() < 1e-9
    s = solve(P, SolveOptions(loop=(c[0].start, c[0].end, 8), resample_fps=30))
    assert np.abs(s.local_rot[0, 1:] - s.local_rot[-1, 1:]).max() < 1e-9


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
