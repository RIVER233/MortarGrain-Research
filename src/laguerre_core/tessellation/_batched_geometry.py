from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from laguerre_core.tessellation._geo_types import _CellGeometryState

__all__ = ["BatchedCells", "pack_cell_states", "pack_states_from_arrays"]


class _CellVertices(np.ndarray):
    def __bool__(self) -> bool:
        return bool(self.size)


class _FaceArraysView:
    __slots__ = ("_arr", "_f", "_n")

    def __init__(self, arr: dict[str, np.ndarray], f_idx: int) -> None:
        self._arr = arr
        self._f = int(f_idx)
        self._n = int(arr["face_vert_ptrs"][f_idx + 1] - arr["face_vert_ptrs"][f_idx])

    @property
    def adjacent_cell(self) -> int:
        return int(self._arr["face_adjacent"][self._f])

    @property
    def normal(self) -> np.ndarray:
        return np.asarray(self._arr["face_normals"][self._f], dtype=float)

    @property
    def rhs(self) -> float:
        return float(self._arr["face_rhs"][self._f])

    @property
    def domain_plane_index(self) -> int:
        return int(self._arr["face_domain_plane_index"][self._f])

    @property
    def area(self) -> float:
        return float(self._arr["face_areas"][self._f])

    @property
    def vertices(self) -> np.ndarray:
        f0 = int(self._arr["face_vert_ptrs"][self._f])
        return np.asarray(self._arr["face_verts"][f0 : f0 + self._n], dtype=int).view(
            _CellVertices
        )

    @property
    def area_gradient_vertices(self) -> np.ndarray:
        f0 = int(self._arr["face_vert_ptrs"][self._f])
        return np.asarray(self._arr["face_area_grads"][f0 : f0 + self._n], dtype=float)

    def get(self, key: str, default: object = None) -> object:
        try:
            return getattr(self, key)
        except AttributeError:
            return default

    def __getitem__(self, key: str) -> object:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(key) from exc


class _CellArraysView:
    __slots__ = ("id", "volume", "_arr", "_pos", "_faces", "_verts", "_vif")

    def __init__(
        self, *, cell_id: int, volume: float, arr: dict[str, np.ndarray], pos: int
    ) -> None:
        self.id = int(cell_id)
        self.volume = float(volume)
        self._arr = arr
        self._pos = int(pos)
        self._faces: list[_FaceArraysView] | None = None
        self._verts: np.ndarray | None = None
        self._vif: list[np.ndarray] | None = None

    def _vert_range(self) -> tuple[int, int]:
        return (
            int(self._arr["vert_ptrs"][self._pos]),
            int(self._arr["vert_ptrs"][self._pos + 1]),
        )

    @property
    def vertices(self) -> np.ndarray:
        if self._verts is None:
            v0, v1 = self._vert_range()
            self._verts = np.asarray(self._arr["verts"][v0:v1], dtype=float).view(
                _CellVertices
            )
        return self._verts

    @property
    def n_faces(self) -> int:
        return int(
            self._arr["face_ptrs"][self._pos + 1] - self._arr["face_ptrs"][self._pos]
        )

    @property
    def faces(self) -> list[_FaceArraysView]:
        if self._faces is None:
            f0 = int(self._arr["face_ptrs"][self._pos])
            f1 = int(self._arr["face_ptrs"][self._pos + 1])
            self._faces = [_FaceArraysView(self._arr, f) for f in range(f0, f1)]
        return self._faces

    @property
    def volume_gradient_vertices(self) -> np.ndarray:
        v0, v1 = self._vert_range()
        return np.asarray(self._arr["vol_grads"][v0:v1], dtype=float)

    @property
    def vertex_incident_faces(self) -> list[np.ndarray]:
        if self._vif is None:
            v0, v1 = self._vert_range()
            self._vif = [
                np.asarray(
                    self._arr["vif"][
                        int(self._arr["vif_ptrs"][vi]) : int(
                            self._arr["vif_ptrs"][vi + 1]
                        )
                    ],
                    dtype=int,
                )
                for vi in range(v0, v1)
            ]
        return self._vif


@dataclass(frozen=True)
class BatchedCells:
    vertices: np.ndarray
    valid_vertex: np.ndarray
    face_normals: np.ndarray
    valid_face: np.ndarray
    face_adjacent: np.ndarray
    cell_ids: np.ndarray
    owner_indices: np.ndarray
    global_to_batch: dict
    volume_grad_vertices: np.ndarray
    morph_grad_vertices: dict


def pack_cell_states(
    cell_states: list[_CellGeometryState | None],
    metric_keys: tuple[str, ...] | None = None,
) -> BatchedCells:
    _mk = metric_keys or ()
    valid_states = [
        (i, s)
        for i, s in enumerate(cell_states)
        if s is not None and len(s.vertices) >= 4 and (len(s.faces) >= 4)
    ]
    if not valid_states:
        return _empty_batched(_mk)
    C = len(cell_states)
    max_verts = max((len(s.vertices) for _, s in valid_states))
    max_faces = max(
        (
            max((len(vif) for vif in s.vertex_incident_faces))
            if len(s.vertex_incident_faces)
            else 0
            for _, s in valid_states
        )
    )
    vertices = np.full((C, max_verts, 3), np.nan, dtype=float)
    valid_v = np.zeros((C, max_verts), dtype=bool)
    face_normals = np.full((C, max_verts, max_faces, 3), np.nan, dtype=float)
    valid_f = np.zeros((C, max_verts, max_faces), dtype=bool)
    face_adjacent = np.full((C, max_verts, max_faces), -1, dtype=int)
    cell_ids = np.full(C, -1, dtype=int)
    owner_indices = np.full(C, -1, dtype=int)
    vol_grad = np.full((C, max_verts, 3), np.nan, dtype=float)
    morph_grad: dict[str, np.ndarray] = {
        k: np.full((C, max_verts, 3), np.nan, dtype=float) for k in _mk
    }
    global_to_batch: dict[int, int] = {}
    for batch_idx, (_orig_idx, state) in enumerate(valid_states):
        nv = len(state.vertices)
        vertices[batch_idx, :nv] = state.vertices
        valid_v[batch_idx, :nv] = True
        cell_ids[batch_idx] = state.cell_id
        owner_indices[batch_idx] = state.cell_id
        global_to_batch[state.cell_id] = batch_idx
        vol_grad[batch_idx, :nv] = state.volume_grad_vertices[:nv]
        for k in _mk:
            mg = state.morphology_grad_vertices.get(k)
            if mg is not None and len(mg) >= nv:
                morph_grad[k][batch_idx, :nv] = mg[:nv]
        for vidx, face_indices in enumerate(state.vertex_incident_faces):
            if vidx >= nv:
                continue
            for fidx_local, face_idx in enumerate(face_indices):
                if fidx_local >= max_faces:
                    break
                face = state.faces[int(face_idx)]
                face_normals[batch_idx, vidx, fidx_local] = face.normal
                valid_f[batch_idx, vidx, fidx_local] = True
                face_adjacent[batch_idx, vidx, fidx_local] = face.adjacent_cell
    return BatchedCells(
        vertices=vertices,
        valid_vertex=valid_v,
        face_normals=face_normals,
        valid_face=valid_f,
        face_adjacent=face_adjacent,
        cell_ids=cell_ids,
        owner_indices=owner_indices,
        global_to_batch=global_to_batch,
        volume_grad_vertices=vol_grad,
        morph_grad_vertices=morph_grad,
    )


def _empty_batched(metric_keys: tuple[str, ...]) -> BatchedCells:
    return BatchedCells(
        vertices=np.empty((0, 0, 3)),
        valid_vertex=np.empty((0, 0), dtype=bool),
        face_normals=np.empty((0, 0, 0, 3)),
        valid_face=np.empty((0, 0, 0), dtype=bool),
        face_adjacent=np.empty((0, 0, 0), dtype=int),
        cell_ids=np.empty((0,), dtype=int),
        owner_indices=np.empty((0,), dtype=int),
        global_to_batch={},
        volume_grad_vertices=np.empty((0, 0, 3)),
        morph_grad_vertices={},
    )


def pack_states_from_arrays(
    arr: dict[str, np.ndarray],
    pos_of: np.ndarray,
    local_ids: np.ndarray,
    *,
    metric_keys: tuple[str, ...],
    metric_mask: np.ndarray,
    points: np.ndarray,
    weights: np.ndarray,
    domain_planes,
) -> BatchedCells:
    from laguerre_core.tessellation._geo_snapshot_build import (
        _build_cell_geometry_state,
    )

    _mk = metric_keys or ()
    pos_arr = np.asarray(pos_of, dtype=np.int64)
    vert_ptrs = np.asarray(arr["vert_ptrs"], dtype=np.int64)
    face_ptrs = np.asarray(arr["face_ptrs"], dtype=np.int64)
    vif_ptrs = np.asarray(arr["vif_ptrs"], dtype=np.int64)
    vif = np.asarray(arr["vif"], dtype=np.int64)
    verts_arr = np.asarray(arr["verts"], dtype=float)
    vol_grads = np.asarray(arr["vol_grads"], dtype=float)
    fn_flat = np.asarray(arr["face_normals"], dtype=float)
    fa_flat = np.asarray(arr["face_adjacent"], dtype=np.int64)
    mask = np.asarray(metric_mask, dtype=bool)
    ids = [int(li) for li in np.asarray(local_ids, dtype=np.int64)]
    C = len(ids)
    valid: list[tuple[int, int, int]] = []
    for li in ids:
        if li < 0 or li >= len(pos_arr):
            continue
        pos = int(pos_arr[li])
        if pos < 0:
            continue
        nv = int(vert_ptrs[pos + 1] - vert_ptrs[pos])
        nf = int(face_ptrs[pos + 1] - face_ptrs[pos])
        if nv >= 4 and nf >= 4:
            valid.append((li, pos, nv))
    if not valid:
        return _empty_batched(_mk)
    max_verts = max((v[2] for v in valid))
    max_faces = 0
    for _li, pos, _nv in valid:
        for vi in range(int(vert_ptrs[pos]), int(vert_ptrs[pos + 1])):
            max_faces = max(max_faces, int(vif_ptrs[vi + 1]) - int(vif_ptrs[vi]))
    vertices = np.full((C, max_verts, 3), np.nan, dtype=float)
    valid_v = np.zeros((C, max_verts), dtype=bool)
    face_normals = np.full((C, max_verts, max_faces, 3), np.nan, dtype=float)
    valid_f = np.zeros((C, max_verts, max_faces), dtype=bool)
    face_adjacent = np.full((C, max_verts, max_faces), -1, dtype=int)
    cell_ids = np.full(C, -1, dtype=int)
    owner_indices = np.full(C, -1, dtype=int)
    vol_grad = np.full((C, max_verts, 3), np.nan, dtype=float)
    morph_grad: dict[str, np.ndarray] = {
        k: np.full((C, max_verts, 3), np.nan, dtype=float) for k in _mk
    }
    global_to_batch: dict[int, int] = {}
    volumes_arr = np.asarray(arr["volumes"], dtype=float)
    for batch_idx, (li, pos, nv) in enumerate(valid):
        v0 = int(vert_ptrs[pos])
        vertices[batch_idx, :nv] = verts_arr[v0 : v0 + nv]
        valid_v[batch_idx, :nv] = True
        cell_ids[batch_idx] = li
        owner_indices[batch_idx] = li
        global_to_batch[li] = batch_idx
        vol_grad[batch_idx, :nv] = vol_grads[v0 : v0 + nv]
        f_base = int(face_ptrs[pos])
        for vi in range(v0, v0 + nv):
            s = int(vif_ptrs[vi])
            e = int(vif_ptrs[vi + 1])
            flat = vif[s:e] + f_base
            face_normals[batch_idx, vi - v0, : len(flat)] = fn_flat[flat]
            valid_f[batch_idx, vi - v0, : len(flat)] = True
            face_adjacent[batch_idx, vi - v0, : len(flat)] = fa_flat[flat]
        if not bool(mask[li]):
            continue
        view = _CellArraysView(
            cell_id=li, volume=float(volumes_arr[pos]), arr=arr, pos=pos
        )
        state = _build_cell_geometry_state(
            cell=view,
            points=np.asarray(points, dtype=float),
            weights=np.asarray(weights, dtype=float),
            domain_planes=domain_planes,
            metric_keys=_mk,
            compute_morphology=True,
        )
        if state is None:
            continue
        for k in _mk:
            mg = state.morphology_grad_vertices.get(k)
            if mg is not None and len(mg) >= nv:
                morph_grad[k][batch_idx, :nv] = np.asarray(mg, dtype=float)[:nv]
    return BatchedCells(
        vertices=vertices,
        valid_vertex=valid_v,
        face_normals=face_normals,
        valid_face=valid_f,
        face_adjacent=face_adjacent,
        cell_ids=cell_ids,
        owner_indices=owner_indices,
        global_to_batch=global_to_batch,
        volume_grad_vertices=vol_grad,
        morph_grad_vertices=morph_grad,
    )
