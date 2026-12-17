# HumanML3D motion to Unity-ready FBX

Drop a HumanML3D-style `.npy` file into the window and get an `.fbx` with a
22-bone skeleton and baked animation, ready to set as a **Humanoid** rig in
Unity and retarget onto any humanoid character.

![screenshot](screenshot.png)

## Quick start (macOS)

Either build the stand-alone app (see below) or:

1. Double-click **`Start Converter.command`** (first run installs numpy and
   PySide6 into a local `.venv`; needs `python3`). If macOS blocks it, right-click
   it and choose Open.
2. Drag `.npy` files anywhere onto the window. With the defaults, each file is
   converted right away and the `.fbx` is written next to it (or to the "Save to"
   folder). The settings sit in the panel on the right; the line under **Export FBX**
   tells you if you changed something since the last export.
3. In Unity, drag the FBX into Assets, then go to **Rig, Animation Type: Humanoid,
   Apply**. The bones are named so Unity maps every slot automatically. Then go to
   **Animation**, where you can enable *Loop Time* or *Root Transform* baking as needed.

Command line: `python -m h3d2fbx.cli motion.npy [-o out.fbx] [options]`
(`--help` lists every switch; they match the GUI).

## Supported input

| File content | Typical source |
|---|---|
| `(T, 22, 3)` joint positions | HumanML3D `new_joints`, MoMask / T2M-GPT outputs |
| `(22, 3, T)` or `(N, 22, 3, T)` | MDM samples |
| MDM `results.npy` dict (`motion`, `lengths`, `text`) | MDM `sample/generate.py` (every sample is converted; the text prompt is shown) |
| `(T, 263)` feature vectors | HumanML3D `new_joint_vecs`, or raw model output. For normalised features, give Mean.npy/Std.npy |
| `(T, 66)`, `(N, T, 22, 3)`, `.npz` with one of the above | misc |

Pickled `.npy` files (like MDM's `results.npy`) are read with a restricted loader
that only accepts plain NumPy arrays, so a malicious file cannot run code.

## Coordinate and rotation conventions

**Source (switchable in the GUI and CLI).** HumanML3D stores joints as **Y-up,
right-handed, metres, 20 fps**, with every clip rotated so the character
**faces +Z at frame 1** and its **left side on +X**. The 263-dim vector stores
the root heading as a quaternion *half-angle* about +Y plus heading-relative
velocities, and the decoder undoes exactly that. You can override up axis,
facing axis, handedness, unit, frame rate and swapped left/right labels. The
**Auto-detect** button reads them off the file: "up" comes from pelvis to head,
"facing" from the direction the feet point, and handedness from which side the
labelled left hip is on. The preview always shows the result in the converter's
working frame. The figure should stand up, face the green arrow, and have its
blue (left) limbs on its left. The menu next to the time slider switches between
a simple mannequin (made of capsules sized from the skeleton, no body model) and
a stick skeleton.

**Rotations.** The 263-vector's 6D rotation block is not used. It only encodes
swing (it is derived from positions with a shortest-arc solve), so it holds no
information the positions don't. Instead, every bone's rotation is solved from
the positions:

* The rest pose is a **T-pose** built from the performer's own median bone lengths.
  Arms point along the side axis and legs point straight down. Every rest bone has
  identity orientation, so each curve is "rotation away from T-pose".
* Each joint gets a frame made of its bone direction plus a twist reference. The
  pelvis uses the hip line, the chest uses the shoulder line, and arms and legs use
  the elbow or knee hinge axis. The rotation is `frame_now · frame_restᵀ`.
* Hinge axes are blended toward a body-relative fallback when a limb is straight,
  and kept continuous over time, so there are no twist flips.
* Typical fit error (FK of the exported skeleton vs. the input joints) is about
  2 mm average. It is shown after each conversion.

**FBX output.** The default is Unity: Y-up, character faces +Z, centimetres
(UnitScaleFactor 1, so Unity's "Convert Units" gives metres), XYZ Euler, binary
FBX 7.4, source frame rate. Presets for Blender/3ds Max (Z-up) and Unreal (Z-up,
faces +X) are included, and you can switch any field by hand: up axis, facing,
units, Euler order (all six), frame-rate resampling, ASCII or binary, and root
motion (full or in-place).

## Loops

Tick **Export as a seamless loop** under the preview.

* **Suggested** lists the best loop ranges found automatically. Poses are compared
  in the body's own heading frame, so walking and turning don't count as a
  mismatch. Joint velocities are compared too, so the motion carries on the same
  way across the seam. Movement is measured over 0.3 s windows, so stretches
  where the character stands still are never suggested.
* **Start / End** sliders give full manual control. The colour strip shows how well
  each frame matches the start pose (green means a good end frame). Click it to set
  the end, or shift-click to set the start.
* **Seam blend** bends the last N frames so the final pose equals the first. The
  exported clip's first and last frames share the same body pose, which is what
  Unity's *Loop Time* expects. Root travel and turning are kept as root motion.
  Pick an *in place* root motion option for treadmill-style loops.

CLI: `--loop auto` or `--loop START:END` (1-based source frames), `--loop-blend N`.

## Skeleton

`Armature` (null) > `Hips` > `Spine` > `Spine1` > `Spine2` > (`Neck` > `Head`, `Left/RightShoulder` > `Arm` > `ForeArm` > `Hand`),
`Hips` > `Left/RightUpLeg` > `Leg` > `Foot` > `ToeBase`.
Unity slots: Spine1 = Chest, Spine2 = UpperChest, ToeBase = Toes.

## Building a stand-alone Mac app

`./build_mac_app.sh` (PyInstaller, `--onedir`) produces `dist/H3D2FBX.app`.

## Licence and data notes

* MIT licence (see `LICENSE`).
* All code here is original. No SMPL model files, no SMPL/SMPL-X joint
  regressors or templates, no Autodesk FBX SDK, and no code from Blender, SMPLify
  or other converters. The rest skeleton is measured from each input file.
* The only thing taken from HumanML3D is the data layout (joint order, parent
  links, and the 263-vector layout). The HumanML3D repo is MIT-licensed.
* Runtime dependencies: NumPy (BSD-3) and PySide6 / Qt (LGPL-3; the `--onedir`
  app build keeps Qt as separate, replaceable libraries).
* SMPL parameter files (SMPLify output such as `*_smpl_params.npy`) are
  deliberately not supported. Their angles only mean something on the SMPL body
  model, whose licence is non-commercial.
* The motions you convert carry their own terms. HumanML3D is built on AMASS
  (non-commercial), and models trained on it may inherit that.
* `tests/data/sample_walk_joints.npy` is a procedurally generated walk
  (`h3d2fbx/demo.py`), not dataset material.

## Tests

`python tests/test_core.py` runs the pure-NumPy tests (263 decode round-trip, Euler
round-trips, solver accuracy, convention auto-detect, loader shapes, pickle safety, loops).
`tests/variants_check.py`, `ufbx_check.py` and `blender_check.py` re-import
exported FBX files with ufbx or Blender (test-only tools, not shipped) and check
joint positions across every convention switch.
