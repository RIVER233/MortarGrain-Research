from __future__ import annotations
import numpy as np
from laguerre_core.tessellation._geo_types import PSEUDO_INV_RCOND, _CellGeometryState


def _vertex_parameter_jacobians(
    *,
    cell_state: _CellGeometryState,
    points: np.ndarray,
    cell_index_to_local: dict[int, int] | None = None,
    pinv_by_vertex: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(cell_state.vertices, dtype=float)
    n_vertices = int(len(verts))
    n_points = int(len(points))
    use_local = cell_index_to_local is not None
    n_cols = len(cell_index_to_local) if use_local else n_points
    point_jac = np.zeros((n_vertices, n_cols, 3, 3), dtype=float)
    weight_jac = np.zeros((n_vertices, n_cols, 3), dtype=float)
    owner_idx = int(cell_state.cell_id)
    owner_local = cell_index_to_local.get(owner_idx) if use_local else owner_idx
    if use_local and owner_local is None:
        del points
        return (point_jac, weight_jac)
    owner_point = np.asarray(points[owner_idx], dtype=float)
    for vidx, face_indices in enumerate(cell_state.vertex_incident_faces):
        if len(face_indices) < 3:
            continue
        normals = np.stack(
            [
                np.asarray(cell_state.faces[int(face_idx)].normal, dtype=float)
                for face_idx in face_indices
            ],
            axis=0,
        )
        if pinv_by_vertex is None:
            if np.linalg.matrix_rank(normals, tol=PSEUDO_INV_RCOND) < 3:
                continue
            pinv = np.asarray(
                np.linalg.pinv(normals, rcond=PSEUDO_INV_RCOND), dtype=float
            )
        else:
            pinv = np.asarray(pinv_by_vertex[vidx, :, : len(face_indices)], dtype=float)
            if not np.any(np.abs(pinv) > 1e-18):
                continue
        vertex = np.asarray(verts[vidx], dtype=float)
        rhs_owner_point = np.zeros((len(face_indices), 3), dtype=float)
        rhs_owner_weight = np.zeros(len(face_indices), dtype=float)
        point_rhs_by_adj: dict[int, np.ndarray] = {}
        weight_rhs_by_adj: dict[int, np.ndarray] = {}
        for row_idx, face_idx in enumerate(face_indices):
            face = cell_state.faces[int(face_idx)]
            adjacent = int(face.adjacent_cell)
            if adjacent < 0 or adjacent >= n_points:
                continue
            adj_local = cell_index_to_local.get(adjacent) if use_local else adjacent
            if use_local and adj_local is None:
                continue
            rhs_owner_point[row_idx] = 2.0 * (vertex - owner_point)
            rhs_owner_weight[row_idx] = 1.0
            rhs_adj_point = point_rhs_by_adj.setdefault(
                int(adj_local), np.zeros((len(face_indices), 3), dtype=float)
            )
            rhs_adj_point[row_idx] = 2.0 * (
                np.asarray(points[adjacent], dtype=float) - vertex
            )
            rhs_adj_weight = weight_rhs_by_adj.setdefault(
                int(adj_local), np.zeros(len(face_indices), dtype=float)
            )
            rhs_adj_weight[row_idx] = -1.0
        if np.any(rhs_owner_point) or np.any(rhs_owner_weight):
            point_jac[vidx, int(owner_local)] = pinv @ rhs_owner_point
            weight_jac[vidx, int(owner_local)] = pinv @ rhs_owner_weight
        for adj_local, rhs in point_rhs_by_adj.items():
            point_jac[vidx, int(adj_local)] = pinv @ rhs
        for adj_local, rhs in weight_rhs_by_adj.items():
            weight_jac[vidx, int(adj_local)] = pinv @ rhs
    del points
    return (point_jac, weight_jac)


__all__ = ["_vertex_parameter_jacobians"]
