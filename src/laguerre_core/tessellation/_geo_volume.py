from __future__ import annotations
from collections.abc import Sequence
import numpy as np


def _polyhedron_volume_gradient(
    vertices: np.ndarray, faces: Sequence[np.ndarray]
) -> tuple[float, np.ndarray]:
    verts = np.asarray(vertices, dtype=float)
    grad = np.zeros_like(verts, dtype=float)
    volume_raw = 0.0
    for face in faces:
        face_idx = np.asarray(face, dtype=int)
        if face_idx.size < 3:
            continue
        anchor = int(face_idx[0])
        for local_idx in range(1, int(face_idx.size) - 1):
            b_idx = int(face_idx[local_idx])
            c_idx = int(face_idx[local_idx + 1])
            a = verts[anchor]
            b = verts[b_idx]
            c = verts[c_idx]
            tetra = float(np.dot(a, np.cross(b, c)) / 6.0)
            volume_raw += tetra
            grad[anchor] += np.cross(b, c) / 6.0
            grad[b_idx] += np.cross(c, a) / 6.0
            grad[c_idx] += np.cross(a, b) / 6.0
    if volume_raw < 0.0:
        return (float(-volume_raw), -grad)
    return (float(volume_raw), grad)


def _polyhedron_volume_only(vertices: np.ndarray, faces: Sequence[np.ndarray]) -> float:
    verts = np.asarray(vertices, dtype=float)
    volume_raw = 0.0
    for face in faces:
        face_idx = np.asarray(face, dtype=int)
        if face_idx.size < 3:
            continue
        anchor = int(face_idx[0])
        for local_idx in range(1, int(face_idx.size) - 1):
            b_idx = int(face_idx[local_idx])
            c_idx = int(face_idx[local_idx + 1])
            a = verts[anchor]
            b = verts[b_idx]
            c = verts[c_idx]
            volume_raw += float(np.dot(a, np.cross(b, c)) / 6.0)
    return float(abs(volume_raw))


__all__ = ["_polyhedron_volume_gradient", "_polyhedron_volume_only"]
