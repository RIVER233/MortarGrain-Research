from __future__ import annotations


def cell_get(obj: object, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def face_get(obj: object, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def cell_face_count(cell: object) -> int:
    faces = cell_get(cell, "faces", []) or []
    return sum((1 for f in faces if len(face_get(f, "vertices", []) or []) >= 3))
