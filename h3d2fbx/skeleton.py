"""The 22-joint body layout used by HumanML3D (and the models trained on it).

Only the joint *ordering* and *parent links* are taken from the data format;
these are a property of the file format, not of any body model. Bone lengths
and the rest pose are measured from each input file (see solver.py).
"""
JOINT_COUNT = 22

# Index -> data-format joint label (HumanML3D ordering).
SOURCE_JOINTS = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]

# Output bone names. These are chosen so that Unity's Humanoid avatar
# auto-mapping recognises every bone without manual work.
BONE_NAMES = [
    "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg",
    "Spine1", "LeftFoot", "RightFoot", "Spine2", "LeftToeBase", "RightToeBase",
    "Neck", "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm",
    "LeftForeArm", "RightForeArm", "LeftHand", "RightHand",
]

# Unity Humanoid slot for each bone (for documentation / the GUI).
UNITY_HUMANOID = {
    "Hips": "Hips", "LeftUpLeg": "LeftUpperLeg", "RightUpLeg": "RightUpperLeg",
    "LeftLeg": "LeftLowerLeg", "RightLeg": "RightLowerLeg",
    "LeftFoot": "LeftFoot", "RightFoot": "RightFoot",
    "LeftToeBase": "LeftToes", "RightToeBase": "RightToes",
    "Spine": "Spine", "Spine1": "Chest", "Spine2": "UpperChest",
    "Neck": "Neck", "Head": "Head",
    "LeftShoulder": "LeftShoulder", "RightShoulder": "RightShoulder",
    "LeftArm": "LeftUpperArm", "RightArm": "RightUpperArm",
    "LeftForeArm": "LeftLowerArm", "RightForeArm": "RightLowerArm",
    "LeftHand": "LeftHand", "RightHand": "RightHand",
}

# Left <-> right partner of every joint (used for mirroring / label swaps).
MIRROR = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20]

PELVIS, L_HIP, R_HIP, SPINE1, L_KNEE, R_KNEE, SPINE2, L_ANKLE, R_ANKLE, SPINE3, \
    L_FOOT, R_FOOT, NECK, L_COLLAR, R_COLLAR, HEAD, L_SHOULDER, R_SHOULDER, \
    L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = range(22)


def children(j):
    return [c for c, p in enumerate(PARENTS) if p == j]
