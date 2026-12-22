from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from laguerre_core.contracts.protocols import EPS
from laguerre_core.tessellation._geo_area import (
    _compute_face_area_cv,
    _compute_face_distance_cv,
    _face_distance_cv_and_gradient,
    _pca_axis_gradients,
    _pca_axis_values,
    _surface_area_gradient,
    _surface_area_only,
)
from laguerre_core.tessellation._geo_volume import (
    _polyhedron_volume_gradient,
    _polyhedron_volume_only,
)


def _clip_value_and_grad(
    value: float, grad: np.ndarray, *, lower: float, upper: float
) -> tuple[float, np.ndarray]:
    clipped = float(np.clip(value, lower, upper))
    if lower <= value <= upper:
        return (clipped, np.asarray(grad, dtype=float))
    excess = float(max(0.0, lower - value, value - upper))
    attenuation = 1.0 / (1.0 + excess)
    return (clipped, np.asarray(grad, dtype=float) * attenuation)


def _neighbor_anisotropy_and_gradient(
    verts: np.ndarray, faces: Sequence[np.ndarray]
) -> tuple[float, np.ndarray]:
    k = len(faces)
    n_v = len(verts)
    grad = np.zeros_like(verts, dtype=float)
    if k < 2 or n_v < 4:
        return (1.0, grad)
    verts_arr = np.asarray(verts, dtype=float)
    centroid = verts_arr.mean(axis=0)
    dirs_list: list[np.ndarray] = []
    areas_list: list[float] = []
    radii_list: list[float] = []
    fc_list: list[np.ndarray] = []
    fvidx_list: list[np.ndarray] = []
    mv_list: list[int] = []
    valid = np.ones(k, dtype=bool)
    for j, f in enumerate(faces):
        fv_idx = np.asarray(f, dtype=int)
        m = len(fv_idx)
        fvidx_list.append(fv_idx)
        mv_list.append(max(m, 1))
        if m < 3:
            valid[j] = False
            dirs_list.append(np.zeros(3))
            areas_list.append(0.0)
            radii_list.append(1.0)
            fc_list.append(np.zeros(3))
            continue
        fv = verts_arr[fv_idx]
        fc = fv.mean(axis=0)
        fc_list.append(fc)
        direc = fc - centroid
        r_j = float(np.linalg.norm(direc))
        radii_list.append(max(r_j, 1e-12))
        if r_j < 1e-12:
            valid[j] = False
            dirs_list.append(np.zeros(3))
            areas_list.append(0.0)
            continue
        dirs_list.append(direc / r_j)
        total = np.zeros(3, dtype=float)
        for i in range(m):
            v1 = fv[i] - fc
            v2 = fv[(i + 1) % m] - fc
            total += np.cross(v1, v2)
        areas_list.append(float(np.linalg.norm(total)))
    n_valid = int(np.sum(valid))
    if n_valid < 2:
        return (1.0, grad)
    dirs_arr = np.array(dirs_list, dtype=float)
    areas_arr = np.asarray(areas_list, dtype=float)
    w = areas_arr / max(float(np.sum(areas_arr[valid])), 1e-15)
    weighted = dirs_arr * w[:, None]
    c = weighted.T @ dirs_arr
    c = 0.5 * (c + c.T)
    eigvals, eigvecs = np.linalg.eigh(c)
    lam0 = float(eigvals[0])
    lam2 = float(eigvals[2])
    if lam0 < 1e-15 or lam2 < 1e-15:
        return (1.0, grad)
    aniso = lam2 / lam0
    v0 = np.asarray(eigvecs[:, 0], dtype=float)
    v2 = np.asarray(eigvecs[:, 2], dtype=float)
    m = (np.outer(v2, v2) - aniso * np.outer(v0, v0)) / lam0
    d_aniso_dc_list: list[np.ndarray] = []
    global_corr = np.zeros(3, dtype=float)
    for j in range(k):
        if not valid[j]:
            d_aniso_dc_list.append(np.zeros(3))
            continue
        d_j = dirs_list[j]
        r_j = radii_list[j]
        w_j = float(w[j])
        if w_j < 1e-15 or r_j < 1e-12:
            d_aniso_dc_list.append(np.zeros(3))
            continue
        md = m @ d_j
        dmd = float(np.dot(d_j, md))
        d_aniso_dc = 2.0 * w_j * (md - dmd * d_j) / r_j
        d_aniso_dc_list.append(d_aniso_dc)
        m_j = float(mv_list[j])
        fv_idx = fvidx_list[j]
        contrib = d_aniso_dc / m_j
        for vi in fv_idx:
            grad[int(vi)] += contrib
        global_corr += d_aniso_dc
    global_corr /= float(n_v)
    grad -= global_corr
    gnorm = float(np.linalg.norm(grad))
    if gnorm > 100.0:
        grad *= 100.0 / gnorm
    return (aniso, grad)


def _neighbor_anisotropy_from_geometry(
    verts: np.ndarray, faces: Sequence[np.ndarray]
) -> float:
    val, _ = _neighbor_anisotropy_and_gradient(verts, faces)
    return val


def _compute_cell_morphology_state(
    *,
    vertices: np.ndarray,
    faces: Sequence[np.ndarray],
    metric_keys: Sequence[str],
    precomputed_surface_area: float | None = None,
    precomputed_surface_grad: np.ndarray | None = None,
    precomputed_volume: float | None = None,
    precomputed_volume_grad: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, np.ndarray]]:
    verts = np.asarray(vertices, dtype=float)
    grad_zeros = np.zeros_like(verts, dtype=float)
    requested = tuple((str(key) for key in metric_keys))
    if precomputed_volume is not None and precomputed_volume_grad is not None:
        volume = float(precomputed_volume)
        volume_grad = np.asarray(precomputed_volume_grad, dtype=float)
    else:
        volume, volume_grad = _polyhedron_volume_gradient(verts, faces)
    if len(verts) < 4 or volume <= 1e-15:
        default_values = {"sphericity": 1.0, "elongation": 1.0, "flatness": 1.0}
        return (
            volume_grad,
            {
                key: float(default_values[key])
                for key in requested
                if key in default_values
            },
            {key: grad_zeros.copy() for key in requested if key in default_values},
        )
    if precomputed_surface_area is not None and precomputed_surface_grad is not None:
        surface_area = float(precomputed_surface_area)
        surface_grad = np.asarray(precomputed_surface_grad, dtype=float)
    else:
        surface_area, surface_grad = _surface_area_gradient(verts, faces)
    if surface_area <= EPS:
        default_values = {"sphericity": 1.0, "elongation": 1.0, "flatness": 1.0}
        return (
            volume_grad,
            {
                key: float(default_values[key])
                for key in requested
                if key in default_values
            },
            {key: grad_zeros.copy() for key in requested if key in default_values},
        )
    morphology_values: dict[str, float] = {}
    morphology_grads: dict[str, np.ndarray] = {}
    if "sphericity" in requested:
        equiv_radius = float((3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0))
        sphericity_raw = float(4.0 * np.pi * equiv_radius**2 / (surface_area + 1e-15))
        sphericity_grad = sphericity_raw * (
            2.0 / 3.0 * volume_grad / max(volume, EPS)
            - surface_grad / max(surface_area, EPS)
        )
        morphology_values["sphericity"], morphology_grads["sphericity"] = (
            _clip_value_and_grad(sphericity_raw, sphericity_grad, lower=0.0, upper=1.0)
        )
    eigvals, grad_lambda = _pca_axis_gradients(verts)
    axis_lengths = 2.0 * np.sqrt(eigvals + 1e-15)
    grad_axis = np.zeros_like(grad_lambda, dtype=float)
    for axis_idx in range(3):
        if eigvals[axis_idx] > 0.0:
            grad_axis[axis_idx] = grad_lambda[axis_idx] / np.sqrt(
                eigvals[axis_idx] + 1e-15
            )
    if "elongation" in requested:
        raw = float(axis_lengths[0] / (axis_lengths[1] + 1e-15))
        grad = (
            grad_axis[0] / (axis_lengths[1] + 1e-15)
            - axis_lengths[0] * grad_axis[1] / (axis_lengths[1] + 1e-15) ** 2
        )
        morphology_values["elongation"], morphology_grads["elongation"] = (
            _clip_value_and_grad(raw, grad, lower=1.0, upper=10.0)
        )
    if "flatness" in requested:
        raw = float(axis_lengths[1] / (axis_lengths[2] + 1e-15))
        grad = (
            grad_axis[1] / (axis_lengths[2] + 1e-15)
            - axis_lengths[1] * grad_axis[2] / (axis_lengths[2] + 1e-15) ** 2
        )
        morphology_values["flatness"], morphology_grads["flatness"] = (
            _clip_value_and_grad(raw, grad, lower=1.0, upper=10.0)
        )
    if "face_area_cv" in requested:
        morphology_values["face_area_cv"] = _compute_face_area_cv(verts, faces)
        morphology_grads["face_area_cv"] = np.zeros(len(verts), dtype=float)
    if "face_distance_cv" in requested:
        _cv_h, _cv_h_grad = _face_distance_cv_and_gradient(verts, faces)
        _cv_clipped, _cv_grad_clipped = _clip_value_and_grad(
            _cv_h, _cv_h_grad, lower=0.0, upper=5.0
        )
        morphology_values["face_distance_cv"] = _cv_clipped
        morphology_grads["face_distance_cv"] = np.asarray(_cv_grad_clipped, dtype=float)
    if "neighbor_anisotropy" in requested:
        _aniso_val, _aniso_grad = _neighbor_anisotropy_and_gradient(verts, faces)
        _an_clipped, _an_grad_clipped = _clip_value_and_grad(
            _aniso_val, _aniso_grad, lower=1.0, upper=50.0
        )
        morphology_values["neighbor_anisotropy"] = _an_clipped
        morphology_grads["neighbor_anisotropy"] = np.asarray(
            _an_grad_clipped, dtype=float
        )
    return (volume_grad, morphology_values, morphology_grads)


def _compute_cell_morphology_values(
    *,
    vertices: np.ndarray,
    faces: Sequence[np.ndarray],
    metric_keys: Sequence[str],
    volume_hint: float | None = None,
) -> dict[str, float]:
    verts = np.asarray(vertices, dtype=float)
    requested = tuple((str(key) for key in metric_keys))
    if len(verts) < 4:
        return {
            key: 1.0
            for key in requested
            if key in {"sphericity", "elongation", "flatness"}
        }
    if (
        volume_hint is not None
        and np.isfinite(volume_hint)
        and (float(volume_hint) > 0.0)
    ):
        volume = float(volume_hint)
    else:
        volume = _polyhedron_volume_only(verts, faces)
    if volume <= 1e-15:
        return {
            key: 1.0
            for key in requested
            if key in {"sphericity", "elongation", "flatness"}
        }
    surface_area = _surface_area_only(verts, faces)
    if surface_area <= EPS:
        return {
            key: 1.0
            for key in requested
            if key in {"sphericity", "elongation", "flatness"}
        }
    values: dict[str, float] = {}
    if "sphericity" in requested:
        equiv_radius = float((3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0))
        raw = float(4.0 * np.pi * equiv_radius**2 / (surface_area + 1e-15))
        values["sphericity"] = float(np.clip(raw, 0.0, 1.0))
    if "elongation" in requested or "flatness" in requested:
        eigvals = _pca_axis_values(verts)
        axis_lengths = 2.0 * np.sqrt(eigvals + 1e-15)
        if "elongation" in requested:
            values["elongation"] = float(
                np.clip(axis_lengths[0] / (axis_lengths[1] + 1e-15), 1.0, 10.0)
            )
        if "flatness" in requested:
            values["flatness"] = float(
                np.clip(axis_lengths[1] / (axis_lengths[2] + 1e-15), 1.0, 10.0)
            )
    if "face_area_cv" in requested:
        values["face_area_cv"] = _compute_face_area_cv(verts, faces)
    if "face_distance_cv" in requested:
        values["face_distance_cv"] = _compute_face_distance_cv(verts, faces)
    if "neighbor_anisotropy" in requested:
        values["neighbor_anisotropy"] = _neighbor_anisotropy_from_geometry(verts, faces)
    return values


__all__ = [
    "_clip_value_and_grad",
    "_compute_cell_morphology_state",
    "_compute_cell_morphology_values",
    "_neighbor_anisotropy_and_gradient",
    "_neighbor_anisotropy_from_geometry",
]
