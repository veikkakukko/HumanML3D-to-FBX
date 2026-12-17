"""High level API: file in, FBX out."""
import dataclasses
import os
from dataclasses import dataclass, field

import numpy as np

from .conventions import InputConvention, OutputConvention, output_matrix
from .fbx_scene import write_fbx
from .loader import load_motion, decode_features263, MotionSource
from .rotmath import matrix_to_euler, unroll_euler
from .skeleton import BONE_NAMES, PARENTS
from .solver import SolveOptions, solve, fit_error


@dataclass
class Job:
    input_path: str
    output_path: str = ""
    sample_index: int = 0
    inp: InputConvention = field(default_factory=InputConvention)
    out: OutputConvention = field(default_factory=OutputConvention)
    solve: SolveOptions = field(default_factory=SolveOptions)
    mean_path: str = ""     # optional Mean.npy for normalised 263 features
    std_path: str = ""      # optional Std.npy


def source_joints(src: MotionSource, index=0, mean_path="", std_path=""):
    """Raw joints (T,22,3) in the *file's* coordinates for one sample."""
    s = src.samples[index]
    if src.kind == "features263":
        mean = np.load(mean_path) if mean_path else None
        std = np.load(std_path) if std_path else None
        return decode_features263(s, mean, std)
    return s


def run(job: Job, log=print):
    src = load_motion(job.input_path)
    if src.note:
        log(src.note)
    n = len(src.samples)
    if not 0 <= job.sample_index < n:
        raise ValueError(f"Sample {job.sample_index} requested but the file has {n}.")
    raw = source_joints(src, job.sample_index, job.mean_path, job.std_path)
    if src.kind == "features263" and not job.mean_path:
        # sanity: normalised features give a tiny/huge body
        h = np.median(np.linalg.norm(raw[:, 15] - raw[:, 0], axis=-1))
        if not 0.2 < h < 2.0:
            log("Warning: decoded body size looks wrong; the 263-dim features may be "
                "normalised. Supply Mean.npy/Std.npy.")
    canon = job.inp.to_canonical(raw)
    opts = dataclasses.replace(job.solve)
    opts.source_fps = job.inp.fps
    opts.resample_fps = job.out.fps
    if opts.loop == "auto":
        from .loop import suggest_loops
        cands = suggest_loops(canon, job.inp.fps)
        if not cands:
            raise ValueError("Clip is too short to find a loop.")
        opts.loop = (cands[0].start, cands[0].end, max(2, int(round(0.4 * job.inp.fps))))
        log("Auto loop: " + cands[0].describe(job.inp.fps))
    solved = solve(canon, opts)
    mean_err, max_err = fit_error(solved)

    A = output_matrix(job.out)
    scale = 100.0 if job.out.unit == "cm" else 1.0
    usf = 1.0 if job.out.unit == "cm" else 100.0

    rest_t = solved.rest_offsets @ A.T * scale
    rest_t[0] = (A @ solved.rest_root) * scale
    root = solved.root_pos.copy()
    if job.out.root_motion in ("in_place_xz", "in_place_all"):
        root[:, [0, 2]] = root[:1, [0, 2]] * 0
    if job.out.root_motion == "in_place_all":
        root[:, 1] = solved.rest_root[1]
    root_t = root @ A.T * scale

    local = A[None, None] @ solved.local_rot @ A.T[None, None]
    order = job.out.euler_order
    eul = np.stack([unroll_euler(matrix_to_euler(local[:, j], order), order)
                    for j in range(local.shape[1])], axis=1)
    rot_deg = np.degrees(eul)

    skeleton = dict(names=BONE_NAMES, parents=PARENTS, rest_translation=rest_t,
                    rest_rotation_deg=np.zeros_like(rest_t))
    label = src.labels[job.sample_index] if src.labels else ""
    take = os.path.splitext(os.path.basename(job.output_path or job.input_path))[0] or "Take 001"
    anim = dict(fps=solved.fps, rot_deg=rot_deg, root_translation=root_t, take_name=take)
    settings = dict(up=job.out.up, unit_scale_factor=usf, euler_order=order,
                    armature_name="Armature", creator="h3d2fbx",
                    bone_display_size=3.0 if job.out.unit == "cm" else 0.03)
    if opts.loop:
        log(f"Loop: source frames {opts.loop[0] + 1}-{opts.loop[1] + 1}, "
            f"seam blended over {opts.loop[2]} frames")
    out_path = job.output_path or os.path.splitext(job.input_path)[0] + (
        f"_{job.sample_index}" if n > 1 else "") + ("_loop" if job.solve.loop else "") + ".fbx"
    size = write_fbx(out_path, skeleton, anim, settings, binary=job.out.binary)
    info = dict(output=out_path, bytes=size, frames=len(rot_deg), fps=solved.fps,
                samples=n, label=label, kind=src.kind,
                mean_error_cm=mean_err * 100, max_error_cm=max_err * 100, loop=opts.loop)
    log(f"Wrote {out_path}: {len(rot_deg)} frames @ {solved.fps:g} fps, "
        f"fit error mean {mean_err*100:.2f} cm / max {max_err*100:.2f} cm")
    return info
