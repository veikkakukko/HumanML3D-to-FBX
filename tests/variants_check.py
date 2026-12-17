"""Round-trip test across convention switches, verified with ufbx (test-only)."""
import sys, itertools
import numpy as np
import ufbx
sys.path.insert(0, sys.argv[1])
from h3d2fbx.conventions import InputConvention, OutputConvention, output_matrix, AXES, UNITS
from h3d2fbx.convert import Job, run
from h3d2fbx.solver import SolveOptions, resample_linear

names = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot",
         "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder",
         "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
canon = np.load(sys.argv[2])            # canonical joints (Y-up, faces +Z, metres)
keep = []


def fbx_positions(path, n):
    import subprocess, os
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "ufbx_dump.py"), path, str(n), "/tmp/vt_dump.npz"], check=True)
    d = np.load("/tmp/vt_dump.npz")
    return d["pos"], float(d["fps"])


def to_source(ic: InputConvention, P):
    """Inverse of InputConvention.to_canonical: fabricate a file in that convention."""
    M = ic.matrix()
    from h3d2fbx.skeleton import MIRROR
    if ic.swap_left_right:
        P = P[:, MIRROR]
    return (P @ np.linalg.inv(M).T) / UNITS[ic.unit]


fails = 0
cases = [
    (InputConvention(), OutputConvention()),
    (InputConvention("+Z", "-Y", "right", "cm"), OutputConvention()),
    (InputConvention("+Y", "+Z", "left", "m"), OutputConvention(euler_order="ZXY")),
    (InputConvention("-X", "+Y", "left", "mm", True), OutputConvention(up="Z", unit="m")),
    (InputConvention(), OutputConvention(facing="-Z", euler_order="YZX", binary=False)),
    (InputConvention(), OutputConvention(fps=60, euler_order="ZYX")),
    (InputConvention(), OutputConvention(fps=30, up="Z", facing="+X", euler_order="XZY")),
    (InputConvention(), OutputConvention(euler_order="YXZ", root_motion="in_place_xz")),
]
for k, (ic, oc) in enumerate(cases):
    src = to_source(ic, canon)
    np.save("/tmp/vt_in.npy", src.astype(np.float32))
    job = Job("/tmp/vt_in.npy", f"/tmp/vt_{k}.fbx", 0, ic, oc, SolveOptions(), "", "")
    info = run(job, log=lambda *a: None)
    exp, fps = resample_linear(canon, 20.0, oc.fps)
    if oc.root_motion == "in_place_xz":
        exp = exp.copy(); exp[..., [0, 2]] -= exp[:, :1, [0, 2]]
    exp = exp @ output_matrix(oc).T
    got, gfps = fbx_positions(f"/tmp/vt_{k}.fbx", len(exp))
    err = np.linalg.norm(got - exp, axis=-1)
    ok = err.mean() < 0.005 and abs(gfps - fps) < 1e-6
    fails += not ok
    print(f"case {k}: {'OK ' if ok else 'FAIL'} mean {err.mean()*100:.2f} cm max {err.max()*100:.2f} cm fps {gfps}")
sys.exit(1 if fails else 0)
