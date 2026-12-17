"""Reading motion files.

Supported inputs (all .npy, optionally a .npz holding one of them):
  * joint positions  (T, 22, 3)   e.g. HumanML3D/new_joints, MoMask/T2M-GPT output
  * joint positions  (22, 3, T)   e.g. one MDM sample
  * flattened joints (T, 66)
  * feature vectors  (T, 263)     HumanML3D/new_joint_vecs (decoded to joints here)
  * MDM-style results dict {'motion': (N, 22, 3, T), 'lengths': ..., 'text': ...}

Pickled .npy files (object arrays / dicts) are read with a *restricted*
unpickler that only allows plain NumPy arrays, so a malicious file cannot run
code. Nothing is ever loaded with numpy's allow_pickle=True.
"""
import io
import pickle
import zipfile
from dataclasses import dataclass, field

import numpy as np

from .rotmath import quat_inv, quat_rotate

FEATURE_DIM_HUMANML3D = 263
J = 22


class LoadError(Exception):
    pass


class _NumpyOnlyUnpickler(pickle.Unpickler):
    _ALLOWED = {
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("builtins", "slice"),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        if module.startswith("numpy") and name.endswith("DType"):
            # numpy >= 2 dtype classes (e.g. numpy.dtypes.Float32DType)
            return super().find_class(module, name)
        if module.split(".")[0] == "torch":
            raise LoadError(
                "This file contains PyTorch tensors, not HumanML3D data. Files named like "
                "'*_smpl_params*.npy' are SMPLify / SMPL body-model fits (mesh vertices + SMPL "
                "pose angles), which this converter does not read. Convert the generator's own "
                "output instead, e.g. MDM's results.npy.")
        raise LoadError(f"Refusing to load '{module}.{name}' from a pickled file "
                        "(only plain NumPy data is allowed).")


def _read_npy_bytes(raw):
    bio = io.BytesIO(raw)
    try:
        return np.load(bio, allow_pickle=False)
    except ValueError:
        pass  # object array -> pickled payload
    bio.seek(0)
    version = np.lib.format.read_magic(bio)
    if version == (1, 0):
        np.lib.format.read_array_header_1_0(bio)
    else:
        np.lib.format.read_array_header_2_0(bio)
    obj = _NumpyOnlyUnpickler(bio).load()
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        obj = obj.item()
    return obj


def read_file(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:4] == b"PK\x03\x04":  # .npz
        out = {}
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for name in z.namelist():
                if name.endswith(".npy"):
                    out[name[:-4]] = _read_npy_bytes(z.read(name))
        return out
    return _read_npy_bytes(raw)


@dataclass
class MotionSource:
    """What the loader found inside a file."""
    kind: str                       # "joints" or "features263"
    samples: list                   # list of float arrays: (T,22,3) or (T,263)
    labels: list = field(default_factory=list)   # text prompt per sample
    note: str = ""


def _as_samples(obj):
    """Turn an arbitrary loaded object into a MotionSource."""
    if isinstance(obj, dict):
        if "motion" in obj:
            mot = np.asarray(obj["motion"], dtype=np.float64)
            lengths = obj.get("lengths")
            texts = obj.get("text")
            src = _as_samples(mot)
            if lengths is not None:
                lengths = np.asarray(lengths).reshape(-1)
                src.samples = [s[: int(lengths[i])] if i < len(lengths) else s
                               for i, s in enumerate(src.samples)]
            if texts is not None:
                texts = list(np.asarray(texts).reshape(-1))
                src.labels = [str(texts[i % len(texts)]) for i in range(len(src.samples))]
            return src
        if "thetas" in obj and "root_translation" in obj:
            raise LoadError(
                "This is an SMPL parameter file (SMPLify output: 'thetas' + 'root_translation'), "
                "not HumanML3D data. Its angles only make sense on the SMPL body model, which "
                "this converter deliberately does not use. Convert the generator's own output "
                "instead, e.g. MDM's results.npy.")
        for key in ("joints", "positions", "joint_positions", "pose", "arr_0"):
            if key in obj:
                return _as_samples(obj[key])
        keys = ", ".join(map(str, obj.keys()))
        raise LoadError(f"The file holds a dictionary with keys [{keys}] but no motion "
                        "array this tool understands (expected 'motion' or 'joints').")

    a = np.asarray(obj)
    if a.dtype == object:
        raise LoadError("Unsupported object array in file.")
    a = a.astype(np.float64)
    s = a.shape
    if a.ndim == 2 and s[1] == FEATURE_DIM_HUMANML3D:
        return MotionSource("features263", [a])
    if a.ndim == 3 and s[0] in (1,) and s[2] == FEATURE_DIM_HUMANML3D:
        return MotionSource("features263", [a[0]])
    if a.ndim == 2 and s[1] == J * 3:
        return MotionSource("joints", [a.reshape(-1, J, 3)])
    if a.ndim == 3 and s[1:] == (J, 3):
        return MotionSource("joints", [a])
    if a.ndim == 3 and s[:2] == (J, 3):
        return MotionSource("joints", [np.moveaxis(a, -1, 0)])
    if a.ndim == 3 and s[1] > J and s[2] == 3:
        return MotionSource("joints", [a[:, :J]],
                            note=f"File has {s[1]} joints; using the first 22 (body).")
    if a.ndim == 4 and s[1:3] == (J, 3):        # (N, 22, 3, T)
        return MotionSource("joints", [np.moveaxis(x, -1, 0) for x in a])
    if a.ndim == 4 and s[2:] == (J, 3):         # (N, T, 22, 3)
        return MotionSource("joints", list(a))
    if a.ndim == 4 and s[1] == FEATURE_DIM_HUMANML3D and s[2] == 1:   # MDM raw (N,263,1,T)
        return MotionSource("features263", [x[:, 0].T for x in a])
    raise LoadError(f"Unrecognised array shape {s}. Expected (T,22,3), (22,3,T), (T,66), "
                    "(T,263) or an MDM results file.")


def load_motion(path):
    return _as_samples(read_file(path))


def decode_features263(feat, mean=None, std=None):
    """HumanML3D 263-dim feature vector -> global joint positions (T,22,3).

    Layout: [0] root yaw velocity, [1:3] root XZ velocity (in the body's
    heading frame), [3] root height, [4:67] the 21 non-root joints relative to
    the root in the heading frame, then 6D rotations, local velocities and foot
    contacts (unused here). The root yaw is stored as a quaternion half-angle
    about +Y, as in the original data pipeline.
    """
    feat = np.asarray(feat, dtype=np.float64)
    if mean is not None and std is not None:
        feat = feat * std + mean
    T = len(feat)
    yaw = np.zeros(T)
    yaw[1:] = feat[:-1, 0]
    yaw = np.cumsum(yaw)
    q = np.zeros((T, 4))
    q[:, 0] = np.cos(yaw)
    q[:, 2] = np.sin(yaw)
    qi = quat_inv(q)

    vel = np.zeros((T, 3))
    vel[1:, [0, 2]] = feat[:-1, 1:3]
    root = np.cumsum(quat_rotate(qi, vel), axis=0)
    root[:, 1] = feat[:, 3]

    local = feat[:, 4:4 + (J - 1) * 3].reshape(T, J - 1, 3)
    glob = quat_rotate(np.repeat(qi[:, None], J - 1, axis=1), local)
    glob[..., 0] += root[:, None, 0]
    glob[..., 2] += root[:, None, 2]
    return np.concatenate([root[:, None], glob], axis=1)
