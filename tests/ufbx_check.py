"""Independent check with ufbx (MIT, test-only): evaluate world joint positions
per frame and compare with canonical input joints (metres, Y-up)."""
import sys, json
import numpy as np
import ufbx

fbx, joints_npy = sys.argv[1], sys.argv[2]
names = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot",
         "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder",
         "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
scene = ufbx.load_file(fbx)
_keep = []
st = scene.anim_stacks[0]
fps = scene.settings.frames_per_second
J = np.load(joints_npy)
T = len(J)
pos = np.zeros((T, 22, 3))
for t in range(T):
    sc = ufbx.evaluate_scene(scene, st.anim, t / fps); _keep.append(sc)
    for j, n in enumerate(names):
        m = sc.find_node(n).node_to_world
        pos[t, j] = [m.c3.x, m.c3.y, m.c3.z]
scale = scene.settings.unit_meters
pos *= scale
d = np.linalg.norm(pos - J, axis=-1)
s = scene.settings
print(json.dumps(dict(fps=fps, unit_m=scale, up=str(s.axes.up), front=str(s.axes.front),
                      rot_order=str(scene.find_node("LeftArm").rotation_order),
                      mean_err_m=float(d.mean()), max_err_m=float(d.max()))))
