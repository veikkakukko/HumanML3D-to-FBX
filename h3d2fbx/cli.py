"""Command line: python -m h3d2fbx.cli input.npy [-o out.fbx] [options]"""
import argparse
import sys

from .conventions import InputConvention, OutputConvention, AXES, UNITS
from .convert import Job, run
from .rotmath import EULER_ORDERS
from .solver import SolveOptions


def _parse_loop(text, blend):
    if not text:
        return None
    if text == "auto":
        return "auto"
    a, b = text.split(":")
    return (int(a) - 1, int(b) - 1, blend)


def main(argv=None):
    ap = argparse.ArgumentParser(description="HumanML3D .npy -> FBX for Unity Humanoid")
    ap.add_argument("input", nargs="+")
    ap.add_argument("-o", "--output", default="", help="output .fbx (single input only)")
    ap.add_argument("--sample", type=int, default=-1, help="sample index (-1 = all)")
    ap.add_argument("--in-up", default="+Y", choices=list(AXES))
    ap.add_argument("--in-forward", default="+Z", choices=list(AXES))
    ap.add_argument("--in-handedness", default="right", choices=["right", "left"])
    ap.add_argument("--in-unit", default="m", choices=list(UNITS))
    ap.add_argument("--swap-lr", action="store_true")
    ap.add_argument("--fps", type=float, default=20.0, help="source frame rate")
    ap.add_argument("--out-up", default="Y", choices=["Y", "Z"])
    ap.add_argument("--out-facing", default="+Z", choices=["+Z", "-Z", "+X", "-X"])
    ap.add_argument("--out-unit", default="cm", choices=["cm", "m"])
    ap.add_argument("--out-fps", type=float, default=0.0)
    ap.add_argument("--euler", default="XYZ", choices=EULER_ORDERS)
    ap.add_argument("--ascii", action="store_true")
    ap.add_argument("--root-motion", default="full", choices=["full", "in_place_xz", "in_place_all"])
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--loop", default="", help="'auto' or START:END (1-based source frames)")
    ap.add_argument("--loop-blend", type=int, default=8, help="frames used to close the loop seam")
    ap.add_argument("--mean", default="")
    ap.add_argument("--std", default="")
    a = ap.parse_args(argv)

    from .loader import load_motion
    ok = True
    for path in a.input:
        try:
            n = len(load_motion(path).samples)
            idxs = range(n) if a.sample < 0 else [a.sample]
            for i in idxs:
                out = a.output if (a.output and len(a.input) == 1 and len(idxs) == 1) else ""
                job = Job(path, out, i,
                          InputConvention(a.in_up, a.in_forward, a.in_handedness, a.in_unit, a.swap_lr, a.fps),
                          OutputConvention(a.out_up, a.out_facing, a.out_unit, a.out_fps, a.euler,
                                           not a.ascii, a.root_motion),
                          SolveOptions(smooth_sigma=a.smooth, symmetric=a.symmetric,
                                       loop=_parse_loop(a.loop, a.loop_blend)),
                          a.mean, a.std)
                run(job)
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{path}: {e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
