"""Minimal FBX 7.4 writer (binary and ASCII), written from the publicly
documented structure of the format. No Autodesk SDK is required.

A document is a tree of `Node(name, props, children)`. Property values are
typed by Python type, or explicitly with the helpers below.
"""
import struct
import zlib

import numpy as np

FBX_VERSION = 7400

# Well-known constant header values that FBX readers accept together.
_FILE_ID = b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1"
_FOOTER_ID = b"\xfa\xbc\xab\x09\xd0\xc8\xd4\x66\xb1\x76\xfb\x83\x1c\xf7\x26\x7e"
_FOOTER_MAGIC = b"\xf8\x5a\x8c\x6a\xde\xf5\xd9\x7e\xec\xe9\x0c\xe3\x75\x8f\x29\x0b"
CREATION_TIME = "1970-01-01 10:00:00:000"
SEP = "\x00\x01"   # separates "Name" and "Class" in binary object names


class I32(int):
    pass


class I64(int):
    pass


class I16(int):
    pass


class F32(float):
    pass


class Raw(bytes):
    pass


class Arr:
    """Typed array property: code in 'i' 'l' 'f' 'd' 'b'."""
    def __init__(self, code, values):
        dt = {"i": "<i4", "l": "<i8", "f": "<f4", "d": "<f8", "b": "<u1"}[code]
        self.code = code
        self.values = np.ascontiguousarray(np.asarray(values).astype(dt).reshape(-1))


class Node:
    __slots__ = ("name", "props", "children")

    def __init__(self, name, props=(), children=None):
        self.name = name
        self.props = list(props)
        self.children = list(children or [])

    def add(self, name, *props):
        n = Node(name, props)
        self.children.append(n)
        return n

    def append(self, node):
        self.children.append(node)
        return node


# ------------------------------------------------------------------ binary --
def _prop_bytes(v):
    if isinstance(v, bool):
        return b"C" + struct.pack("<B", 1 if v else 0)
    if isinstance(v, I16):
        return b"Y" + struct.pack("<h", v)
    if isinstance(v, I64):
        return b"L" + struct.pack("<q", v)
    if isinstance(v, (I32, np.int32)):
        return b"I" + struct.pack("<i", int(v))
    if isinstance(v, int):
        if -2**31 <= v < 2**31:
            return b"I" + struct.pack("<i", v)
        return b"L" + struct.pack("<q", v)
    if isinstance(v, F32):
        return b"F" + struct.pack("<f", v)
    if isinstance(v, float):
        return b"D" + struct.pack("<d", v)
    if isinstance(v, Raw):
        return b"R" + struct.pack("<I", len(v)) + bytes(v)
    if isinstance(v, str):
        b = v.encode("utf-8")
        return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(v, Arr):
        data = v.values.tobytes()
        if len(data) > 128:
            comp = zlib.compress(data)
            return (v.code.encode() + struct.pack("<III", len(v.values), 1, len(comp)) + comp)
        return v.code.encode() + struct.pack("<III", len(v.values), 0, len(data)) + data
    raise TypeError(f"Unsupported FBX property type: {type(v)!r}")


_NULL_RECORD = b"\x00" * 13


def _write_node(out, node):
    start = len(out)
    props = b"".join(_prop_bytes(p) for p in node.props)
    name = node.name.encode("ascii")
    out += struct.pack("<III", 0, len(node.props), len(props))
    out += struct.pack("<B", len(name)) + name + props
    if node.children or not node.props:
        for c in node.children:
            _write_node(out, c)
        out += _NULL_RECORD
    struct.pack_into("<I", out, start, len(out))


def to_binary(top_nodes):
    out = bytearray(b"Kaydara FBX Binary  \x00\x1a\x00")
    out += struct.pack("<I", FBX_VERSION)
    for n in top_nodes:
        _write_node(out, n)
    out += _NULL_RECORD
    out += _FOOTER_ID
    pad = 16 - (len(out) % 16)
    out += b"\x00" * pad
    out += struct.pack("<I", 0)
    out += struct.pack("<I", FBX_VERSION)
    out += b"\x00" * 120
    out += _FOOTER_MAGIC
    return bytes(out)


# ------------------------------------------------------------------- ascii --
def _ascii_str(s):
    if SEP in s:
        name, cls = s.split(SEP, 1)
        s = f"{cls}::{name}"
    return '"' + s.replace('"', "&quot;") + '"'


def _ascii_scalar(v):
    if isinstance(v, bool):
        return "T" if v else "F"     # FBX ASCII writes bools as Y/N or T/F for C props
    if isinstance(v, int):
        return str(int(v))
    if isinstance(v, float):
        return repr(float(v))
    if isinstance(v, str):
        return _ascii_str(v)
    if isinstance(v, Raw):
        return '"' + bytes(v).hex() + '"'
    raise TypeError(type(v))


def _ascii_node(lines, node, depth):
    ind = "\t" * depth
    arrays = [p for p in node.props if isinstance(p, Arr)]
    if arrays:
        a = arrays[0].values
        vals = ",".join(repr(float(x)) if a.dtype.kind == "f" else str(int(x)) for x in a)
        lines.append(f"{ind}{node.name}: *{len(a)} {{")
        lines.append(f"{ind}\ta: {vals}")
        lines.append(f"{ind}}}")
        return
    head = f"{ind}{node.name}: " + ", ".join(_ascii_scalar(p) for p in node.props)
    if node.children or not node.props:
        lines.append(head.rstrip() + " {")
        for c in node.children:
            _ascii_node(lines, c, depth + 1)
        lines.append(ind + "}")
    else:
        lines.append(head)


def to_ascii(top_nodes):
    lines = ["; FBX 7.4.0 project file", "; Created by h3d2fbx", "; " + "-" * 60, ""]
    for n in top_nodes:
        if n.name == "FileId":      # binary-only record
            continue
        _ascii_node(lines, n, 0)
    return ("\n".join(lines) + "\n").encode("utf-8")


# ----------------------------------------------------------- P70 helpers --
def p70(parent, name, type1, type2, flags, *values):
    """Add a 'P' entry to a Properties70 block."""
    return parent.add("P", name, type1, type2, flags, *values)
