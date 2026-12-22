from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from laguerre_core.contracts.protocols import EPS


def _polygon_area_gradient(
    vertices: np.ndarray, face_indices: np.ndarray
) -> tuple[float, np.ndarray]:
    verts = np.asarray(vertices, dtype=float)
    face_idx = np.asarray(face_indices, dtype=int)
    grad = np.zeros_like(verts, dtype=float)
    if face_idx.size < 3:
        return (0.0, grad)
    poly = verts[face_idx]
    area_vector = np.zeros(3, dtype=float)
    for row_idx in range(int(face_idx.size)):
        area_vector += np.cross(poly[row_idx], poly[(row_idx + 1) % int(face_idx.size)])
    area_vector *= 0.5
    area = float(np.linalg.norm(area_vector))
    if area <= EPS:
        return (0.0, grad)
    unit = area_vector / area
    for row_idx, vidx in enumerate(face_idx):
        prev_v = poly[row_idx - 1]
        next_v = poly[(row_idx + 1) % int(face_idx.size)]
        grad[int(vidx)] += 0.5 * (np.cross(unit, prev_v) + np.cross(next_v, unit))
    return (area, grad)


def _polygon_area_only(vertices: np.ndarray, face_indices: np.ndarray) -> float:
    verts = np.asarray(vertices, dtype=float)
    face_idx = np.asarray(face_indices, dtype=int)
    if face_idx.size < 3:
        return 0.0
    poly = verts[face_idx]
    area_vector = np.zeros(3, dtype=float)
    for row_idx in range(int(face_idx.size)):
        area_vector += np.cross(poly[row_idx], poly[(row_idx + 1) % int(face_idx.size)])
    return float(0.5 * np.linalg.norm(area_vector))


def _surface_area_gradient(
    vertices: np.ndarray, faces: Sequence[np.ndarray]
) -> tuple[float, np.ndarray]:
    verts = np.asarray(vertices, dtype=float)
    grad = np.zeros_like(verts, dtype=float)
    total_area = 0.0
    for face in faces:
        area, face_grad = _polygon_area_gradient(verts, np.asarray(face, dtype=int))
        total_area += float(area)
        grad += np.asarray(face_grad, dtype=float)
    return (float(total_area), grad)


def _surface_area_only(vertices: np.ndarray, faces: Sequence[np.ndarray]) -> float:
    verts = np.asarray(vertices, dtype=float)
    total_area = 0.0
    for face in faces:
        total_area += float(_polygon_area_only(verts, np.asarray(face, dtype=int)))
    return float(total_area)


def _pca_axis_gradients(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(vertices, dtype=float)
    n_verts = int(len(verts))
    if n_verts <= 1:
        return (np.zeros(3, dtype=float), np.zeros((3, n_verts, 3), dtype=float))
    center = np.mean(verts, axis=0)
    centered = verts - center
    cov = np.asarray(centered.T @ centered / float(max(n_verts - 1, 1)), dtype=float)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(np.maximum(eigvals, 0.0))[::-1]
    eigvals = np.maximum(np.asarray(eigvals[order], dtype=float), 0.0)
    eigvecs = np.asarray(eigvecs[:, order], dtype=float)
    grad_lambda = np.zeros((3, n_verts, 3), dtype=float)
    denom = float(max(n_verts - 1, 1))
    for axis_idx in range(3):
        direction = eigvecs[:, axis_idx]
        proj = centered @ direction
        grad_lambda[axis_idx] = 2.0 / denom * proj[:, None] * direction[None, :]
    return (eigvals, grad_lambda)


def _pca_axis_values(vertices: np.ndarray) -> np.ndarray:
    verts = np.asarray(vertices, dtype=float)
    n_verts = int(len(verts))
    if n_verts <= 1:
        return np.zeros(3, dtype=float)
    center = np.mean(verts, axis=0)
    centered = verts - center
    cov = np.asarray(centered.T @ centered / float(max(n_verts - 1, 1)), dtype=float)
    eigvals = np.linalg.eigvalsh(cov)
    order = np.argsort(np.maximum(eigvals, 0.0))[::-1]
    return np.maximum(np.asarray(eigvals[order], dtype=float), 0.0)


def _compute_face_area_cv(verts: np.ndarray, faces: Sequence[np.ndarray]) -> float:
    face_areas = []
    for f in faces:
        fv = np.asarray([verts[vi] for vi in f], dtype=float)
        if len(fv) >= 3:
            center = fv.mean(axis=0)
            area = 0.0
            for i in range(len(fv)):
                v1 = fv[i] - center
                v2 = fv[(i + 1) % len(fv)] - center
                area += 0.5 * np.linalg.norm(np.cross(v1, v2))
            face_areas.append(area)
    if len(face_areas) >= 2:
        fa = np.array(face_areas)
        return float(np.std(fa) / max(np.mean(fa), 1e-15))
    return 0.0


def _compute_face_distance_cv(verts: np.ndarray, faces: Sequence[np.ndarray]) -> float:
    k = len(faces)
    if k < 2:
        return 0.0
    verts_arr = np.asarray(verts, dtype=float)
    if len(verts_arr) < 4:
        return 0.0
    centroid = verts_arr.mean(axis=0)
    dists = []
    for f in faces:
        fv = np.asarray([verts_arr[vi] for vi in f], dtype=float)
        if len(fv) < 3:
            continue
        fc = fv.mean(axis=0)
        total = np.zeros(3, dtype=float)
        m = len(fv)
        for i in range(m):
            v1 = fv[i] - fc
            v2 = fv[(i + 1) % m] - fc
            total += np.cross(v1, v2)
        nrm = float(np.linalg.norm(total))
        if nrm < 1e-15:
            continue
        raw_normal = total / nrm
        to_face = fc - centroid
        if float(np.dot(raw_normal, to_face)) < 0.0:
            normal = -raw_normal
        else:
            normal = raw_normal
        dists.append(float(np.dot(normal, fc - centroid)))
    if len(dists) < 2:
        return 0.0
    da = np.asarray(dists, dtype=float)
    mean_d = float(np.mean(da))
    if mean_d < 1e-15:
        return 0.0
    return float(np.std(da) / mean_d)


def _face_distance_cv_and_gradient(
    verts: np.ndarray, faces: Sequence[np.ndarray]
) -> tuple[float, np.ndarray]:
    k = len(faces)
    n_v = len(verts)
    grad = np.zeros_like(verts, dtype=float)
    if k < 2 or n_v < 4:
        return (0.0, grad)
    verts_arr = np.asarray(verts, dtype=float)
    centroid = verts_arr.mean(axis=0)
    face_dists = np.empty(k, dtype=float)
    face_normals = np.empty((k, 3), dtype=float)
    face_areas = np.empty(k, dtype=float)
    face_centers = np.empty((k, 3), dtype=float)
    face_vcounts = np.empty(k, dtype=int)
    face_vidx: list[np.ndarray] = []
    valid_mask = np.ones(k, dtype=bool)
    for j, f in enumerate(faces):
        fv_idx = np.asarray(f, dtype=int)
        m = len(fv_idx)
        face_vidx.append(fv_idx)
        face_vcounts[j] = max(m, 1)
        if m < 3:
            valid_mask[j] = False
            face_dists[j] = 0.0
            face_normals[j] = 0.0
            face_areas[j] = 1.0
            face_centers[j] = 0.0
            continue
        fv = verts_arr[fv_idx]
        fc = fv.mean(axis=0)
        face_centers[j] = fc
        total = np.zeros(3, dtype=float)
        for i in range(m):
            v1 = fv[i] - fc
            v2 = fv[(i + 1) % m] - fc
            total += np.cross(v1, v2)
        a_j = float(np.linalg.norm(total))
        if a_j < 1e-15:
            valid_mask[j] = False
            face_dists[j] = 0.0
            face_normals[j] = 0.0
            face_areas[j] = 1.0
            continue
        face_areas[j] = a_j
        raw_n = total / a_j
        to_face = fc - centroid
        if float(np.dot(raw_n, to_face)) < 0.0:
            face_normals[j] = -raw_n
        else:
            face_normals[j] = raw_n
        face_dists[j] = float(np.dot(face_normals[j], fc - centroid))
    n_valid = int(np.sum(valid_mask))
    if n_valid < 2:
        return (0.0, grad)
    h_valid = face_dists[valid_mask]
    mu = float(np.mean(h_valid))
    if mu < 1e-15:
        return (0.0, grad)
    sigma = float(np.std(h_valid))
    if sigma < 1e-12:
        return (0.0, grad)
    cv = sigma / mu
    d_cv_dh = np.zeros(k, dtype=float)
    inv_denom = 1.0 / (float(n_valid) * mu)
    for j in range(k):
        if not valid_mask[j]:
            continue
        d_cv_dh[j] = ((face_dists[j] - mu) / sigma - cv) * inv_denom
    _areas_valid = face_areas[valid_mask]
    _area_floor = (
        max(0.05 * float(np.median(_areas_valid)), 1e-06)
        if len(_areas_valid) > 0
        else 1e-06
    )
    for j in range(k):
        if not valid_mask[j]:
            continue
        coeff = d_cv_dh[j]
        if abs(coeff) < 1e-18:
            continue
        n_j = face_normals[j]
        a_j = max(face_areas[j], _area_floor)
        d_j = face_centers[j] - centroid
        m_j = float(face_vcounts[j])
        fv_idx = face_vidx[j]
        for a_local, vi in enumerate(fv_idx):
            prev_vi = int(fv_idx[(a_local - 1) % int(m_j)])
            next_vi = int(fv_idx[(a_local + 1) % int(m_j)])
            edge_across = verts_arr[prev_vi] - verts_arr[next_vi]
            n_change = np.cross(edge_across, d_j)
            n_change = (n_change - float(np.dot(n_j, n_change)) * n_j) / a_j
            grad[int(vi)] += coeff * n_change
    grad_norm = float(np.linalg.norm(grad))
    if grad_norm > 100.0:
        grad *= 100.0 / grad_norm
    return (cv, grad)


__all__ = [
    "_compute_face_area_cv",
    "_compute_face_distance_cv",
    "_face_distance_cv_and_gradient",
    "_pca_axis_gradients",
    "_pca_axis_values",
    "_polygon_area_gradient",
    "_polygon_area_only",
    "_surface_area_gradient",
    "_surface_area_only",
]
