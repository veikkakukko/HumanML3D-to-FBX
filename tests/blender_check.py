"""Re-import an FBX with Blender (test tool only, not shipped) and compare
animated bone positions with the input joints (canonical metres)."""
import sys, json
import numpy as np
import bpy

fbx, joints_npy = sys.argv[1], sys.argv[2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=fbx, automatic_bone_orientation=False)
arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
names = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot",
         "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder",
         "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
J = np.load(joints_npy)
sc = bpy.context.scene
act = arm.animation_data.action
f0, f1 = [int(round(x)) for x in act.frame_range]
print("frame range", f0, f1, "fps", sc.render.fps, sc.render.fps_base)
pos = []
for f in range(f0, f1 + 1):
    sc.frame_set(f)
    pos.append([list(arm.matrix_world @ arm.pose.bones[n].head) for n in names])
pos = np.array(pos)
n = min(len(pos), len(J))
A, B = pos[:n].reshape(-1, 3), J[:n].reshape(-1, 3)
# expected mapping for Y-up FBX into Blender Z-up: (x, y, z) -> (x, -z, y)
B_bl = np.stack([B[:, 0], -B[:, 2], B[:, 1]], -1)
d = np.linalg.norm(A - B_bl, axis=-1)
print(json.dumps(dict(frames_blender=len(pos), frames_input=len(J),
                      mean_err_m=float(d.mean()), max_err_m=float(d.max()),
                      first_frame_hips=A[0].tolist(), expected=B_bl[0].tolist())))
