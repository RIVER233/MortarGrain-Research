from __future__ import annotations
import logging
from collections.abc import Mapping, Sequence
import numpy as np
from laguerre_core.contracts.protocols import MORPH_METRIC_KEYS
from laguerre_core.tessellation._geo_morphology import (
    _compute_cell_morphology_state,
    _compute_cell_morphology_values,
)
from laguerre_core.tessellation._geo_types import (
    FACE_MATCH_TOL,
    DifferentiableGeometrySnapshot,
    _AnalyticGeometryPayload,
    _CellGeometryState,
    _FacePlane,
)
from laguerre_core.tessellation._geo_volume import _polyhedron_volume_gradient
from laguerre_core.tessellation.tessellation_backend import run_geogram_tessellation


def _domain_planes_from_spec(
    domain_spec: Mapping[str, object],
) -> list[tuple[np.ndarray, float]]:
    domain_type = str(domain_spec.get("type", "box")).strip().lower()
    if domain_type == "box":
        limits = np.asarray(domain_spec["limits"], dtype=float)
        return [
            (np.array([1.0, 0.0, 0.0], dtype=float), float(limits[0, 1])),
            (np.array([-1.0, 0.0, 0.0], dtype=float), float(-limits[0, 0])),
            (np.array([0.0, 1.0, 0.0], dtype=float), float(limits[1, 1])),
            (np.array([0.0, -1.0, 0.0], dtype=float), float(-limits[1, 0])),
            (np.array([0.0, 0.0, 1.0], dtype=float), float(limits[2, 1])),
            (np.array([0.0, 0.0, -1.0], dtype=float), float(-limits[2, 0])),
        ]
    if domain_type == "cylinder":
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float).reshape(2)
        radius = float(domain_spec["radius"])
        n_sides = max(int(domain_spec.get("n_sides", 64)), 8)
        offset = radius * float(np.cos(np.pi / float(n_sides)))
        planes: list[tuple[np.ndarray, float]] = []
        for idx in range(n_sides):
            theta = 2.0 * np.pi * float(idx) / float(n_sides)
            normal = np.array([np.cos(theta), np.sin(theta), 0.0], dtype=float)
            rhs = float(center_xy[0] * normal[0] + center_xy[1] * normal[1] + offset)
            planes.append((normal, rhs))
        planes.extend(
            [
                (np.array([0.0, 0.0, 1.0], dtype=float), float(domain_spec["zmax"])),
                (np.array([0.0, 0.0, -1.0], dtype=float), float(-domain_spec["zmin"])),
            ]
        )
        return planes
    raise ValueError(
        f"Unsupported domain type for analytic geometry backend: {domain_type}"
    )


def _match_boundary_plane(
    face_vertices: np.ndarray, domain_planes: Sequence[tuple[np.ndarray, float]]
) -> tuple[np.ndarray, float, int]:
    best_idx = -1
    best_err = float("inf")
    for plane_idx, (normal, rhs) in enumerate(domain_planes):
        err = float(
            np.max(np.abs(np.asarray(face_vertices, dtype=float) @ normal - rhs))
        )
        if err < best_err:
            best_idx = int(plane_idx)
            best_err = err
    if best_idx < 0:
        raise ValueError("Failed to match boundary face to a domain plane")
    if best_err > FACE_MATCH_TOL:
        raise ValueError(
            f"Boundary face does not match any domain plane within tolerance: {best_err:.3e}"
        )
    normal, rhs = domain_planes[best_idx]
    return (np.asarray(normal, dtype=float).copy(), float(rhs), int(best_idx))


def _cell_face_index_arrays(cell: object) -> list[np.ndarray]:
    raw_faces = list(getattr(cell, "faces", []) or [])
    face_indices: list[np.ndarray] = []
    for face in raw_faces:
        indices = np.asarray(face.get("vertices", []) or [], dtype=int)
        if indices.size >= 3:
            face_indices.append(indices.copy())
    return face_indices


def _build_vertex_incidence(
    *, n_vertices: int, faces: Sequence[_FacePlane]
) -> tuple[np.ndarray, ...]:
    incident: list[list[int]] = [[] for _ in range(int(n_vertices))]
    for face_idx, face in enumerate(faces):
        for vidx in np.asarray(face.vertex_indices, dtype=int):
            if 0 <= int(vidx) < int(n_vertices):
                incident[int(vidx)].append(int(face_idx))
    return tuple((np.asarray(row, dtype=int) for row in incident))


def _build_cell_geometry_state(
    *,
    cell: object,
    points: np.ndarray,
    weights: np.ndarray,
    domain_planes: Sequence[tuple[np.ndarray, float]],
    metric_keys: Sequence[str],
    compute_morphology: bool = True,
) -> _CellGeometryState | None:
    cell_id = int(getattr(cell, "id", -1))
    verts = np.asarray(getattr(cell, "vertices", []) or [], dtype=float)
    if cell_id < 0 or verts.ndim != 2 or verts.shape[1] != 3 or (len(verts) < 4):
        return None
    raw_faces = list(getattr(cell, "faces", []) or [])
    faces: list[_FacePlane] = []
    _has_cpp_normals = False
    for face in raw_faces:
        vertex_indices = np.asarray(face.get("vertices", []) or [], dtype=int)
        if vertex_indices.size < 3:
            continue
        adjacent = int(face.get("adjacent_cell", -1))
        cpp_normal = face.get("normal")
        if cpp_normal is not None:
            _has_cpp_normals = True
            normal = np.asarray(cpp_normal, dtype=float)
            rhs = float(face.get("rhs", 0.0))
            domain_plane_index = int(face.get("domain_plane_index", -1))
            source = "domain" if adjacent < 0 else "neighbor"
        elif 0 <= adjacent < len(points):
            normal = 2.0 * (
                np.asarray(points[adjacent], dtype=float)
                - np.asarray(points[cell_id], dtype=float)
            )
            rhs = float(
                np.dot(points[adjacent], points[adjacent])
                - float(weights[adjacent])
                - np.dot(points[cell_id], points[cell_id])
                + float(weights[cell_id])
            )
            domain_plane_index = -1
            source = "neighbor"
        else:
            normal, rhs, domain_plane_index = _match_boundary_plane(
                verts[vertex_indices], domain_planes
            )
            source = "domain"
        faces.append(
            _FacePlane(
                vertex_indices=vertex_indices.copy(),
                normal=np.asarray(normal, dtype=float),
                rhs=float(rhs),
                adjacent_cell=adjacent,
                source=source,
                domain_plane_index=int(domain_plane_index),
            )
        )
    if len(faces) <= 0:
        return None
    face_indices = [np.asarray(face.vertex_indices, dtype=int) for face in faces]
    _cpp_surf_area: float | None = None
    _cpp_surf_grad: np.ndarray | None = None
    if compute_morphology and _has_cpp_normals:
        _all_have = all(
            (
                raw_faces[i].get("area") is not None
                and raw_faces[i].get("area_gradient_vertices") is not None
                for i in range(len(raw_faces))
                if len(raw_faces[i].get("vertices", [])) >= 3
            )
        )
        if _all_have:
            _total_area = 0.0
            _total_grad = np.zeros_like(verts, dtype=float)
            for _, rf in enumerate(raw_faces):
                _fv = rf.get("vertices", [])
                if len(_fv) < 3:
                    continue
                _total_area += float(rf["area"])
                _fag = rf["area_gradient_vertices"]
                for k, vi in enumerate(_fv):
                    if k < len(_fag):
                        _g = _fag[k]
                        _total_grad[int(vi)] += np.asarray(_g, dtype=float)
            _cpp_surf_area = float(_total_area)
            _cpp_surf_grad = _total_grad
    _cpp_vol = getattr(cell, "volume", 0.0)
    _cpp_vol_grad_raw = getattr(cell, "volume_gradient_vertices", None)
    if _cpp_vol_grad_raw is not None and len(_cpp_vol_grad_raw) == len(verts):
        _cpp_vol_grad = np.asarray(_cpp_vol_grad_raw, dtype=float)
    else:
        _cpp_vol_grad = None
    if compute_morphology:
        volume_grad, morph_values, morph_grads = _compute_cell_morphology_state(
            vertices=verts,
            faces=face_indices,
            metric_keys=metric_keys,
            precomputed_surface_area=_cpp_surf_area,
            precomputed_surface_grad=_cpp_surf_grad,
            precomputed_volume=float(_cpp_vol) if _cpp_vol else None,
            precomputed_volume_grad=_cpp_vol_grad,
        )
    else:
        volume_grad = (
            _cpp_vol_grad
            if _cpp_vol_grad is not None
            else _polyhedron_volume_gradient(verts, face_indices)[1]
        )
        morph_values = {}
        morph_grads = {}
    cpp_vif = getattr(cell, "vertex_incident_faces", None)
    if cpp_vif is not None and len(cpp_vif) == len(verts):
        vif: tuple[tuple[int, ...], ...] = tuple(
            (
                tuple((int(fi) for fi in incident))
                if incident is not None and len(incident) > 0
                else ()
                for incident in cpp_vif
            )
        )
    else:
        vif = _build_vertex_incidence(n_vertices=len(verts), faces=faces)
    return _CellGeometryState(
        cell_id=cell_id,
        vertices=verts.copy(),
        faces=tuple(faces),
        vertex_incident_faces=vif,
        volume_grad_vertices=np.asarray(volume_grad, dtype=float),
        morphology_values=dict(morph_values),
        morphology_grad_vertices={
            key: np.asarray(val, dtype=float).copy() for key, val in morph_grads.items()
        },
    )


def _build_snapshot(
    *,
    points: np.ndarray,
    weights: np.ndarray,
    domain_spec: Mapping[str, object],
    metric_keys: Sequence[str],
    logger: logging.Logger,
    morphology_cell_ids: np.ndarray | None = None,
    build_cell_states: bool = False,
) -> DifferentiableGeometrySnapshot:
    points_arr = np.asarray(points, dtype=float)
    weights_arr = np.asarray(weights, dtype=float)
    cells = run_geogram_tessellation(
        points=points_arr,
        weights=weights_arr,
        domain_spec=dict(domain_spec),
        logger=logger,
    )
    metric_names = tuple((str(key) for key in metric_keys))
    n_cells = int(len(points_arr))
    volumes = np.zeros(n_cells, dtype=float)
    morphology = {key: np.full(n_cells, np.nan, dtype=float) for key in metric_names}
    cells_by_id: list[object | None] = [None] * n_cells
    cell_states: list[_CellGeometryState | None] = [None] * n_cells
    active_ids = None
    if morphology_cell_ids is not None:
        active_ids = {
            int(idx)
            for idx in np.asarray(morphology_cell_ids, dtype=int).reshape(-1).tolist()
            if 0 <= int(idx) < n_cells
        }
    domain_planes = tuple(_domain_planes_from_spec(domain_spec))
    for cell in cells:
        cell_id = int(getattr(cell, "id", -1))
        if cell_id < 0 or cell_id >= n_cells:
            continue
        cells_by_id[cell_id] = cell
        volumes[cell_id] = max(float(getattr(cell, "volume", 0.0)), 0.0)
        if active_ids is not None and cell_id not in active_ids:
            continue
        if build_cell_states:
            state = _build_cell_geometry_state(
                cell=cell,
                points=points_arr,
                weights=weights_arr,
                domain_planes=domain_planes,
                metric_keys=metric_names,
            )
            cell_states[cell_id] = state
            if state is None:
                continue
            values = state.morphology_values
        else:
            verts = np.asarray(getattr(cell, "vertices", []) or [], dtype=float)
            face_indices = _cell_face_index_arrays(cell)
            values = _compute_cell_morphology_values(
                vertices=verts,
                faces=face_indices,
                metric_keys=metric_names,
                volume_hint=volumes[cell_id],
            )
        for key in metric_names:
            if key in values:
                morphology[key][cell_id] = float(values[key])
    missing_ids = [idx for idx, cell in enumerate(cells_by_id) if cell is None]
    return DifferentiableGeometrySnapshot(
        volumes=volumes,
        morphology=morphology,
        metadata={
            "backend": "geogram_analytic",
            "missing_cell_count": int(len(missing_ids)),
            "missing_cell_ids": [int(cid) for cid in missing_ids[:64]],
            "morphology_cell_count": int(
                len(active_ids)
                if active_ids is not None
                else int(np.sum(np.isfinite(volumes) & (volumes > 0.0)))
            ),
            "cell_states_built": bool(build_cell_states),
        },
        payload=_AnalyticGeometryPayload(
            points=points_arr.copy(),
            weights=weights_arr.copy(),
            domain_spec=dict(domain_spec),
            metric_keys=metric_names,
            cells_by_id=tuple(cells_by_id),
            domain_planes=domain_planes,
            cell_states=cell_states,
        ),
    )


def _ensure_payload(
    *,
    points: np.ndarray,
    weights: np.ndarray,
    domain_spec: Mapping[str, object],
    snapshot: DifferentiableGeometrySnapshot,
    metric_keys: Sequence[str],
    logger: logging.Logger,
) -> _AnalyticGeometryPayload:
    payload = snapshot.payload
    if isinstance(payload, _AnalyticGeometryPayload):
        if (
            payload.points.shape == np.asarray(points, dtype=float).shape
            and payload.weights.shape == np.asarray(weights, dtype=float).shape
            and np.allclose(payload.points, np.asarray(points, dtype=float))
            and np.allclose(payload.weights, np.asarray(weights, dtype=float))
        ):
            return payload
    rebuilt = _build_snapshot(
        points=np.asarray(points, dtype=float),
        weights=np.asarray(weights, dtype=float),
        domain_spec=domain_spec,
        metric_keys=metric_keys,
        logger=logger,
        build_cell_states=False,
    )
    rebuilt_payload = rebuilt.payload
    if not isinstance(rebuilt_payload, _AnalyticGeometryPayload):
        raise RuntimeError("Analytic CGAL snapshot did not carry an analytic payload")
    return rebuilt_payload


def _ensure_cell_state(
    *, payload: _AnalyticGeometryPayload, cell_id: int, compute_morphology: bool = True
) -> _CellGeometryState | None:
    idx = int(cell_id)
    if idx < 0 or idx >= len(payload.cells_by_id):
        return None
    state = payload.cell_states[idx]
    if state is not None and (
        compute_morphology is False or state.morphology_grad_vertices
    ):
        return state
    cell = payload.cells_by_id[idx]
    if cell is None:
        return None
    state = _build_cell_geometry_state(
        cell=cell,
        points=np.asarray(payload.points, dtype=float),
        weights=np.asarray(payload.weights, dtype=float),
        domain_planes=payload.domain_planes,
        compute_morphology=compute_morphology,
        metric_keys=payload.metric_keys,
    )
    payload.cell_states[idx] = state
    return state


def make_geogram_analytic_geometry_evaluator(
    *,
    metrics: Sequence[str] = MORPH_METRIC_KEYS,
    logger: logging.Logger | None = None,
    build_cell_states: bool = False,
):
    metric_keys = tuple((str(key) for key in metrics))
    local_logger = logger or logging.getLogger(__name__)

    def _evaluate(
        *,
        points: np.ndarray,
        weights: np.ndarray,
        domain_spec: Mapping[str, object],
        real_mask: np.ndarray | None = None,
    ) -> DifferentiableGeometrySnapshot:
        morphology_cell_ids = None
        if real_mask is not None:
            mask = np.asarray(real_mask, dtype=bool).reshape(-1)
            n_pts = len(np.asarray(points, dtype=float))
            if len(mask) < n_pts:
                _pad = np.zeros(n_pts - len(mask), dtype=bool)
                mask = np.concatenate([mask, _pad])
            elif len(mask) > n_pts:
                mask = mask[:n_pts]
            morphology_cell_ids = np.flatnonzero(mask).astype(int)
        return _build_snapshot(
            points=np.asarray(points, dtype=float),
            weights=np.asarray(weights, dtype=float),
            domain_spec=domain_spec,
            metric_keys=metric_keys,
            logger=local_logger,
            morphology_cell_ids=morphology_cell_ids,
            build_cell_states=build_cell_states,
        )

    return _evaluate


def make_geogram_analytic_geometry_backend(
    *, metrics: Sequence[str] = MORPH_METRIC_KEYS, logger: logging.Logger | None = None
):
    from laguerre_core.tessellation.sparse_jacobian import (
        make_sparse_geogram_jacobian_evaluator,
    )

    return (
        make_geogram_analytic_geometry_evaluator(metrics=metrics, logger=logger),
        make_sparse_geogram_jacobian_evaluator(metrics=metrics, logger=logger),
    )


__all__ = [
    "_build_cell_geometry_state",
    "_build_snapshot",
    "_build_vertex_incidence",
    "_cell_face_index_arrays",
    "_domain_planes_from_spec",
    "_ensure_cell_state",
    "_ensure_payload",
    "_match_boundary_plane",
    "make_geogram_analytic_geometry_backend",
    "make_geogram_analytic_geometry_evaluator",
]
