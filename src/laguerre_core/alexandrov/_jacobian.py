from __future__ import annotations
from collections.abc import Sequence
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

__all__ = [
    "build_weight_jacobian_from_cells",
    "_build_weight_jacobian",
    "_jacobian_from_face_arrays",
    "_polygon_area_3d",
]
from laguerre_core.contracts.protocols import EPS


def _jacobian_from_face_arrays(
    *,
    owner: np.ndarray,
    adjacent: np.ndarray,
    area: np.ndarray,
    points: np.ndarray,
    count: int,
    active_arr: np.ndarray,
    min_internal_face_area: float,
) -> csr_matrix:
    owner = np.asarray(owner, dtype=np.int64)
    adjacent = np.asarray(adjacent, dtype=np.int64)
    area = np.asarray(area, dtype=float)
    keep = (
        (owner >= 0)
        & (owner < int(count))
        & (adjacent > owner)
        & (adjacent < int(count))
        & (area > float(min_internal_face_area))
    )
    i, j, a = (owner[keep], adjacent[keep], area[keep])
    if i.size:
        d = np.linalg.norm(points[j] - points[i], axis=1)
        good = d > EPS
        i, j, a, d = (i[good], j[good], a[good], d[good])
    coeff = a / (2.0 * d)
    diag = np.bincount(
        i, weights=np.where(active_arr[i], coeff, 0.0), minlength=int(count)
    ) + np.bincount(
        j, weights=np.where(active_arr[j], coeff, 0.0), minlength=int(count)
    )
    both = active_arr[i] & active_arr[j]
    idx = np.arange(int(count))
    rows = np.concatenate([i[both], j[both], idx])
    cols = np.concatenate([j[both], i[both], idx])
    data = np.concatenate([-coeff[both], -coeff[both], diag])
    return coo_matrix(
        (data, (rows, cols)), shape=(int(count), int(count)), dtype=float
    ).tocsr()


def _build_weight_jacobian(
    *,
    cells: Sequence[object],
    points: np.ndarray,
    count: int,
    min_internal_face_area: float,
    active_mask: np.ndarray | None = None,
) -> csr_matrix:
    points_arr = np.asarray(points, dtype=float)
    if active_mask is not None:
        active_arr = np.asarray(active_mask, dtype=bool)
        if len(active_arr) != int(count):
            raise ValueError("active_mask length mismatch")
    else:
        active_arr = np.ones(int(count), dtype=bool)
    face_arrays = getattr(cells, "face_arrays", None)
    if face_arrays is not None:
        return _jacobian_from_face_arrays(
            owner=face_arrays[0],
            adjacent=face_arrays[1],
            area=face_arrays[2],
            points=points_arr,
            count=int(count),
            active_arr=active_arr,
            min_internal_face_area=float(min_internal_face_area),
        )
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    diag = np.zeros(int(count), dtype=float)
    for cell in cells:
        if cell is None:
            continue
        cell_id = int(cell.id)
        if cell_id < 0 or cell_id >= int(count):
            continue
        vertices = getattr(cell, "vertices", None)
        if vertices is None:
            continue
        if not isinstance(vertices, np.ndarray):
            vertices = np.asarray(vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            continue
        for face in list(getattr(cell, "faces", []) or []):
            adjacent = int(
                face.get("adjacent_cell", -1)
                if isinstance(face, dict)
                else getattr(face, "adjacent_cell", -1)
            )
            if adjacent <= cell_id or adjacent >= int(count):
                continue
            area = (
                float(face.get("area", -1.0))
                if isinstance(face, dict)
                else float(getattr(face, "area", -1.0))
            )
            if area <= 0.0:
                face_vertices = (
                    face.get("vertices", [])
                    if isinstance(face, dict)
                    else getattr(face, "vertices", [])
                )
                if len(face_vertices or []) < 3:
                    continue
                polygon = vertices[np.asarray(face_vertices, dtype=int)]
                area = _polygon_area_3d(polygon)
            if area <= float(min_internal_face_area):
                continue
            distance = float(np.linalg.norm(points_arr[adjacent] - points_arr[cell_id]))
            if distance <= EPS:
                continue
            coeff = area / (2.0 * distance)
            cell_active = bool(active_arr[cell_id])
            adj_active = bool(active_arr[adjacent])
            if cell_active and adj_active:
                diag[cell_id] += coeff
                diag[adjacent] += coeff
                rows.extend([cell_id, adjacent])
                cols.extend([adjacent, cell_id])
                data.extend([-coeff, -coeff])
            elif cell_active and (not adj_active):
                diag[cell_id] += coeff
            elif adj_active and (not cell_active):
                diag[adjacent] += coeff
    if len(diag) == 0:
        return csr_matrix((0, 0), dtype=float)
    rows.extend(range(int(count)))
    cols.extend(range(int(count)))
    data.extend(diag.tolist())
    return coo_matrix(
        (data, (rows, cols)), shape=(int(count), int(count)), dtype=float
    ).tocsr()


def build_weight_jacobian_from_cells(
    *,
    cells: Sequence[object],
    points: np.ndarray,
    count: int,
    min_internal_face_area: float = 1e-10,
    active_mask: np.ndarray | None = None,
) -> csr_matrix:
    return _build_weight_jacobian(
        cells=cells,
        points=points,
        count=count,
        min_internal_face_area=min_internal_face_area,
        active_mask=active_mask,
    )


def _polygon_area_3d(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 3:
        return 0.0
    rolled = np.roll(pts, -1, axis=0)
    area_vector = np.sum(np.cross(pts, rolled), axis=0)
    return float(0.5 * np.linalg.norm(area_vector))
