import gc; gc.disable()
import zipfile
import sys, numpy as np, ufbx
names = ["Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1", "LeftFoot",
         "RightFoot", "Spine2", "LeftToeBase", "RightToeBase", "Neck", "LeftShoulder", "RightShoulder",
         "Head", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand"]
path, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
scene = ufbx.load_file(path); keep = []
fps = scene.settings.frames_per_second
st = scene.anim_stacks[0]; anim = st.anim
pos = np.zeros((n, 22, 3))
for t in range(n):
    sc = ufbx.evaluate_scene(scene, anim, t / fps); keep.append(sc)
    for j, nm in enumerate(names):
        c = sc.find_node(nm).node_to_world.c3
        pos[t, j] = [c.x, c.y, c.z]
np.savez(out, pos=pos * scene.settings.unit_meters, fps=fps)
sys.stdout.flush()
import os; os._exit(0)
