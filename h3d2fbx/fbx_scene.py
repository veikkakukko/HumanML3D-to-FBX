"""Builds the FBX document for an animated skeleton."""
import numpy as np

from .fbx_writer import (Node, Arr, Raw, I32, I64, SEP, p70, CREATION_TIME,
                         _FILE_ID, to_binary, to_ascii, FBX_VERSION)
from .rotmath import EULER_ORDERS

KTIME_SECOND = 46186158000

_TIME_MODES = {120: 1, 100: 2, 60: 3, 50: 4, 48: 5, 30: 6, 25: 10, 24: 11, 1000: 12, 96: 15, 72: 16}


class _Ids:
    def __init__(self):
        self.n = 1_000_000_000

    def __call__(self):
        self.n += 1
        return I64(self.n)


def build_document(skeleton, anim, settings):
    """skeleton: dict(names, parents, rest_translation (J,3), rest_rotation_deg (J,3))
    anim: dict(fps, rot_deg (T,J,3), root_translation (T,3), take_name)
    settings: dict(up, unit_scale_factor, euler_order, armature_name, creator)
    """
    ids = _Ids()
    names, parents = skeleton["names"], skeleton["parents"]
    J = len(names)
    T = len(anim["rot_deg"])
    fps = float(anim["fps"])
    order_idx = EULER_ORDERS.index(settings.get("euler_order", "XYZ"))
    take = anim.get("take_name", "Take 001")
    tick = KTIME_SECOND / fps
    times = np.round(np.arange(T) * tick).astype(np.int64)
    t_stop = I64(int(times[-1]) if T else 0)

    top = []

    # ---------------------------------------------------------- header --
    hdr = Node("FBXHeaderExtension")
    hdr.add("FBXHeaderVersion", I32(1003))
    hdr.add("FBXVersion", I32(FBX_VERSION))
    hdr.add("EncryptionType", I32(0))
    ts = hdr.add("CreationTimeStamp")
    for k, v in (("Version", 1000), ("Year", 1970), ("Month", 1), ("Day", 1), ("Hour", 10),
                 ("Minute", 0), ("Second", 0), ("Millisecond", 0)):
        ts.add(k, I32(v))
    hdr.add("Creator", settings.get("creator", "h3d2fbx"))
    top.append(hdr)
    top.append(Node("FileId", [Raw(_FILE_ID)]))
    top.append(Node("CreationTime", [CREATION_TIME]))
    top.append(Node("Creator", [settings.get("creator", "h3d2fbx")]))

    # ------------------------------------------------- global settings --
    gs = Node("GlobalSettings")
    gs.add("Version", I32(1000))
    pp = gs.add("Properties70")
    if settings.get("up", "Y") == "Y":
        axes = dict(UpAxis=1, UpAxisSign=1, FrontAxis=2, FrontAxisSign=1, CoordAxis=0, CoordAxisSign=1)
    else:  # Z up, right handed, front -Y
        axes = dict(UpAxis=2, UpAxisSign=1, FrontAxis=1, FrontAxisSign=-1, CoordAxis=0, CoordAxisSign=1)
    for k, v in axes.items():
        p70(pp, k, "int", "Integer", "", I32(v))
    p70(pp, "OriginalUpAxis", "int", "Integer", "", I32(axes["UpAxis"]))
    p70(pp, "OriginalUpAxisSign", "int", "Integer", "", I32(1))
    usf = float(settings.get("unit_scale_factor", 1.0))
    p70(pp, "UnitScaleFactor", "double", "Number", "", usf)
    p70(pp, "OriginalUnitScaleFactor", "double", "Number", "", usf)
    p70(pp, "AmbientColor", "ColorRGB", "Color", "", 0.0, 0.0, 0.0)
    p70(pp, "DefaultCamera", "KString", "", "", "Producer Perspective")
    rfps = int(round(fps))
    mode = _TIME_MODES.get(rfps, 14) if abs(fps - rfps) < 1e-6 else 14
    p70(pp, "TimeMode", "enum", "", "", I32(mode))
    p70(pp, "TimeProtocol", "enum", "", "", I32(2))
    p70(pp, "SnapOnFrameMode", "enum", "", "", I32(0))
    p70(pp, "TimeSpanStart", "KTime", "Time", "", I64(0))
    p70(pp, "TimeSpanStop", "KTime", "Time", "", t_stop)
    p70(pp, "CustomFrameRate", "double", "Number", "", fps)
    top.append(gs)

    # ------------------------------------------------------- documents --
    doc_id = ids()
    docs = Node("Documents")
    docs.add("Count", I32(1))
    d = docs.add("Document", doc_id, "Scene", "Scene")
    dp = d.add("Properties70")
    p70(dp, "SourceObject", "object", "", "")
    p70(dp, "ActiveAnimStackName", "KString", "", "", take)
    d.add("RootNode", I64(0))
    top.append(docs)
    top.append(Node("References"))

    # --------------------------------------------------------- objects --
    objects = Node("Objects")
    conns = Node("Connections")

    def C(kind, child, parent, prop=None):
        if prop is None:
            conns.add("C", kind, child, parent)
        else:
            conns.add("C", kind, child, parent, prop)

    def model(name, mtype, t, r):
        mid = ids()
        m = objects.add("Model", mid, name + SEP + "Model", mtype)
        m.add("Version", I32(232))
        mp = m.add("Properties70")
        p70(mp, "RotationOrder", "enum", "", "", I32(order_idx))
        p70(mp, "RotationActive", "bool", "", "", I32(1))
        p70(mp, "InheritType", "enum", "", "", I32(1))
        p70(mp, "DefaultAttributeIndex", "int", "Integer", "", I32(0))
        p70(mp, "Lcl Translation", "Lcl Translation", "", "A", *map(float, t))
        p70(mp, "Lcl Rotation", "Lcl Rotation", "", "A", *map(float, r))
        p70(mp, "Lcl Scaling", "Lcl Scaling", "", "A", 1.0, 1.0, 1.0)
        m.add("Shading", True)
        m.add("Culling", "CullingOff")
        aid = ids()
        a = objects.add("NodeAttribute", aid, name + SEP + "NodeAttribute",
                        "LimbNode" if mtype == "LimbNode" else "Null")
        ap = a.add("Properties70")
        if mtype == "LimbNode":
            p70(ap, "Size", "double", "Number", "", float(settings.get("bone_display_size", 3.0)))
            a.add("TypeFlags", "Skeleton")
        else:
            a.add("TypeFlags", "Null")
        C("OO", aid, mid)
        return mid

    arm_name = settings.get("armature_name", "Armature")
    arm_id = model(arm_name, "Null", (0, 0, 0), (0, 0, 0))
    C("OO", arm_id, I64(0))
    bone_ids = []
    for j in range(J):
        bid = model(names[j], "LimbNode", skeleton["rest_translation"][j], skeleton["rest_rotation_deg"][j])
        bone_ids.append(bid)
        C("OO", bid, arm_id if parents[j] < 0 else bone_ids[parents[j]])

    # ------------------------------------------------------- animation --
    stack_id, layer_id = ids(), ids()
    st = objects.add("AnimationStack", stack_id, take + SEP + "AnimStack", "")
    sp = st.add("Properties70")
    for k in ("LocalStart", "ReferenceStart"):
        p70(sp, k, "KTime", "Time", "", I64(0))
    for k in ("LocalStop", "ReferenceStop"):
        p70(sp, k, "KTime", "Time", "", t_stop)
    objects.add("AnimationLayer", layer_id, "BaseLayer" + SEP + "AnimLayer", "").add("Properties70")
    C("OO", layer_id, stack_id)

    key_flags = Arr("i", [0x00000004])                    # linear interpolation
    key_data = Arr("f", np.array([0, 0, 218434821, 0], np.int32).view(np.float32))
    key_times = Arr("l", times)

    def curve_node(target_id, prop, short, values):
        cn_id = ids()
        cn = objects.add("AnimationCurveNode", cn_id, short + SEP + "AnimCurveNode", "")
        cp = cn.add("Properties70")
        for ax in range(3):
            p70(cp, "d|" + "XYZ"[ax], "Number", "", "A", float(values[0, ax]))
        C("OO", cn_id, layer_id)
        C("OP", cn_id, target_id, prop)
        for ax in range(3):
            cid = ids()
            c = objects.add("AnimationCurve", cid, SEP + "AnimCurve", "")
            c.add("Default", float(values[0, ax]))
            c.add("KeyVer", I32(4009))
            c.add("KeyTime", key_times)
            c.add("KeyValueFloat", Arr("f", values[:, ax]))
            c.add("KeyAttrFlags", key_flags)
            c.add("KeyAttrDataFloat", key_data)
            c.add("KeyAttrRefCount", Arr("i", [T]))
            C("OP", cid, cn_id, "d|" + "XYZ"[ax])

    curve_node(bone_ids[0], "Lcl Translation", "T", np.asarray(anim["root_translation"]))
    for j in range(J):
        curve_node(bone_ids[j], "Lcl Rotation", "R", np.asarray(anim["rot_deg"][:, j]))

    # ------------------------------------------------------ definitions --
    counts = {}
    for o in objects.children:
        counts[o.name] = counts.get(o.name, 0) + 1
    defs = Node("Definitions")
    defs.add("Version", I32(100))
    defs.add("Count", I32(sum(counts.values()) + 1))
    defs.add("ObjectType", "GlobalSettings").add("Count", I32(1))
    for name, n in counts.items():
        defs.add("ObjectType", name).add("Count", I32(n))

    top += [defs, objects, conns]

    takes = Node("Takes")
    takes.add("Current", take)
    tk = takes.add("Take", take)
    tk.add("FileName", take.replace(" ", "_") + ".tak")
    tk.add("LocalTime", I64(0), t_stop)
    tk.add("ReferenceTime", I64(0), t_stop)
    top.append(takes)
    return top


def write_fbx(path, skeleton, anim, settings, binary=True):
    nodes = build_document(skeleton, anim, settings)
    data = to_binary(nodes) if binary else to_ascii(nodes)
    with open(path, "wb") as f:
        f.write(data)
    return len(data)
