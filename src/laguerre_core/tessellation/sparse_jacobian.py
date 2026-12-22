from __future__ import annotations
import contextlib
import logging
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.sparse import csr_matrix
from laguerre_core.tessellation._batched_geometry import (
    pack_cell_states,
    pack_states_from_arrays,
)
from laguerre_core.tessellation._geo_types import _SparseRowTable
from laguerre_core.tessellation.analytic_geometry import (
    MORPH_METRIC_KEYS,
    DifferentiableGeometryJacobian,
    DifferentiableGeometrySnapshot,
    _ensure_cell_state,
    _ensure_payload,
    _vertex_parameter_jacobians,
)

_logger = logging.getLogger(__name__)
try:
    import numba as _nb

    _NUMBA_AVAILABLE = True
except ImportError:
    _nb = None
    _NUMBA_AVAILABLE = False
_USE_NUMBA = _NUMBA_AVAILABLE


def _build_neighbor_sets(
    payload, n_cells: int, metric_cell_ids: set[int] | None = None
) -> list[set[int]]:
    metric_ids = metric_cell_ids or set()
    neighbor_sets: list[set[int]] = [set() for _ in range(n_cells)]
    for cell_id in range(n_cells):
        compute_morph = cell_id in metric_ids
        state = _ensure_cell_state(
            payload=payload, cell_id=cell_id, compute_morphology=compute_morph
        )
        if state is None:
            continue
        neighbor_sets[cell_id].add(cell_id)
        for face in state.faces:
            adj = int(face.adjacent_cell)
            if 0 <= adj < n_cells:
                neighbor_sets[cell_id].add(adj)
                neighbor_sets[adj].add(cell_id)
    return neighbor_sets


def _merge_chunk_result(
    r: dict,
    vp_cells: list[int],
    vp_seeds: list[int],
    vp_vals: list[np.ndarray],
    vw_row: list[int],
    vw_col: list[int],
    vw_data: list[float],
    mp_cells: dict[str, list[int]],
    mp_seeds: dict[str, list[int]],
    mp_vals: dict[str, list[np.ndarray]],
    mw_cells: dict[str, list[int]],
    mw_seeds: dict[str, list[int]],
    mw_vals: dict[str, list[float]],
    metric_keys: tuple[str, ...],
) -> None:
    for cid, d in r["vp_rows"].items():
        for sid, vec in d.items():
            vp_cells.append(int(cid))
            vp_seeds.append(int(sid))
            vp_vals.append(vec)
    vw_row.extend(r["vw_row"])
    vw_col.extend(r["vw_col"])
    vw_data.extend(r["vw_data"])
    for key in metric_keys:
        for cid, d in r["mp_rows"][key].items():
            for sid, vec in d.items():
                mp_cells[key].append(int(cid))
                mp_seeds[key].append(int(sid))
                mp_vals[key].append(vec)
        for cid, d in r["mw_rows"][key].items():
            for sid, val in d.items():
                mw_cells[key].append(int(cid))
                mw_seeds[key].append(int(sid))
                mw_vals[key].append(float(val))


def _numba_jacobian_kernel(
    vertices,
    valid_vertex,
    volume_grad,
    face_adjacent,
    valid_face,
    face_local,
    face_normals,
    neighbor_map,
    owner_loc_cell,
    owner_indices,
    points,
    threshold,
    metric_mask,
    morph_grad_data,
    morph_valid,
    vp_rows,
    vp_cols,
    vp_data,
    vp_start,
    vw_rows,
    vw_cols,
    vw_data,
    vw_start,
    mp_rows,
    mp_cols,
    mp_data,
    mp_start,
    mw_rows,
    mw_cols,
    mw_data,
    mw_start,
):
    n_keys = morph_grad_data.shape[0]
    K = owner_indices.shape[0]
    Vmax = vertices.shape[1]
    Fmax = face_adjacent.shape[2]
    Nmax = neighbor_map.shape[1]
    n_points = points.shape[0]
    vp_start[0] = 0
    vw_start[0] = 0
    for ki in range(n_keys):
        mp_start[ki, 0] = 0
        mw_start[ki, 0] = 0
    vp_local = np.zeros((Nmax, 3))
    vw_local = np.zeros(Nmax)
    mp_local = np.zeros((n_keys, Nmax, 3))
    mw_local = np.zeros((n_keys, Nmax))
    vp_cnt = 0
    vw_cnt = 0
    mp_cnt = np.zeros(n_keys, dtype=np.int64)
    mw_cnt = np.zeros(n_keys, dtype=np.int64)
    for k in range(K):
        owner = owner_indices[k]
        owner_loc = owner_loc_cell[k]
        o0 = points[owner, 0]
        o1 = points[owner, 1]
        o2 = points[owner, 2]
        is_metric = metric_mask[k]
        for j in range(Nmax):
            vp_local[j, 0] = 0.0
            vp_local[j, 1] = 0.0
            vp_local[j, 2] = 0.0
            vw_local[j] = 0.0
            for ki in range(n_keys):
                mp_local[ki, j, 0] = 0.0
                mp_local[ki, j, 1] = 0.0
                mp_local[ki, j, 2] = 0.0
                mw_local[ki, j] = 0.0
        for v in range(Vmax):
            if not valid_vertex[k, v]:
                continue
            v0 = vertices[k, v, 0]
            v1 = vertices[k, v, 1]
            v2 = vertices[k, v, 2]
            vg0 = volume_grad[k, v, 0]
            vg1 = volume_grad[k, v, 1]
            vg2 = volume_grad[k, v, 2]
            nvf = 0
            for f in range(Fmax):
                if valid_face[k, v, f]:
                    nvf += 1
            if nvf < 3:
                continue
            g00 = 0.0
            g01 = 0.0
            g02 = 0.0
            g11 = 0.0
            g12 = 0.0
            g22 = 0.0
            for f in range(Fmax):
                if not valid_face[k, v, f]:
                    continue
                n0 = face_normals[k, v, f, 0]
                n1 = face_normals[k, v, f, 1]
                n2 = face_normals[k, v, f, 2]
                g00 += n0 * n0
                g01 += n0 * n1
                g02 += n0 * n2
                g11 += n1 * n1
                g12 += n1 * n2
                g22 += n2 * n2
            det = (
                g00 * (g11 * g22 - g12 * g12)
                - g01 * (g01 * g22 - g12 * g02)
                + g02 * (g01 * g12 - g11 * g02)
            )
            if abs(det) <= 1e-15:
                continue
            inv00 = (g11 * g22 - g12 * g12) / det
            inv01 = (g02 * g12 - g01 * g22) / det
            inv02 = (g01 * g12 - g02 * g11) / det
            inv11 = (g00 * g22 - g02 * g02) / det
            inv12 = (g02 * g01 - g00 * g12) / det
            inv22 = (g00 * g11 - g01 * g01) / det
            for f in range(Fmax):
                if not valid_face[k, v, f]:
                    continue
                loc = face_local[k, v, f]
                if loc < 0:
                    continue
                a = face_adjacent[k, v, f]
                if a < 0 or a >= n_points:
                    continue
                n0 = face_normals[k, v, f, 0]
                n1 = face_normals[k, v, f, 1]
                n2 = face_normals[k, v, f, 2]
                p0 = inv00 * n0 + inv01 * n1 + inv02 * n2
                p1 = inv01 * n0 + inv11 * n1 + inv12 * n2
                p2 = inv02 * n0 + inv12 * n1 + inv22 * n2
                dot = vg0 * p0 + vg1 * p1 + vg2 * p2
                if a == owner:
                    r0 = 2.0 * (o0 - v0)
                    r1 = 2.0 * (o1 - v1)
                    r2 = 2.0 * (o2 - v2)
                    if owner_loc >= 0:
                        vp_local[owner_loc, 0] += dot * r0
                        vp_local[owner_loc, 1] += dot * r1
                        vp_local[owner_loc, 2] += dot * r2
                        vw_local[owner_loc] -= dot
                        if is_metric:
                            for ki in range(n_keys):
                                if morph_valid[ki, k, v]:
                                    mg0 = morph_grad_data[ki, k, v, 0]
                                    mg1 = morph_grad_data[ki, k, v, 1]
                                    mg2 = morph_grad_data[ki, k, v, 2]
                                    mdot = mg0 * p0 + mg1 * p1 + mg2 * p2
                                    mp_local[ki, owner_loc, 0] += mdot * r0
                                    mp_local[ki, owner_loc, 1] += mdot * r1
                                    mp_local[ki, owner_loc, 2] += mdot * r2
                                    mw_local[ki, owner_loc] -= mdot
                    continue
                ro0 = 2.0 * (v0 - o0)
                ro1 = 2.0 * (v1 - o1)
                ro2 = 2.0 * (v2 - o2)
                ra0 = 2.0 * (points[a, 0] - v0)
                ra1 = 2.0 * (points[a, 1] - v1)
                ra2 = 2.0 * (points[a, 2] - v2)
                if owner_loc >= 0:
                    vp_local[owner_loc, 0] += dot * ro0
                    vp_local[owner_loc, 1] += dot * ro1
                    vp_local[owner_loc, 2] += dot * ro2
                    vw_local[owner_loc] += dot
                vp_local[loc, 0] += dot * ra0
                vp_local[loc, 1] += dot * ra1
                vp_local[loc, 2] += dot * ra2
                vw_local[loc] -= dot
                if is_metric:
                    for ki in range(n_keys):
                        if morph_valid[ki, k, v]:
                            mg0 = morph_grad_data[ki, k, v, 0]
                            mg1 = morph_grad_data[ki, k, v, 1]
                            mg2 = morph_grad_data[ki, k, v, 2]
                            mdot = mg0 * p0 + mg1 * p1 + mg2 * p2
                            if owner_loc >= 0:
                                mp_local[ki, owner_loc, 0] += mdot * ro0
                                mp_local[ki, owner_loc, 1] += mdot * ro1
                                mp_local[ki, owner_loc, 2] += mdot * ro2
                                mw_local[ki, owner_loc] += mdot
                            mp_local[ki, loc, 0] += mdot * ra0
                            mp_local[ki, loc, 1] += mdot * ra1
                            mp_local[ki, loc, 2] += mdot * ra2
                            mw_local[ki, loc] -= mdot
        vw_diag = 0.0
        for j in range(Nmax):
            g = neighbor_map[k, j]
            if g < 0:
                continue
            vp0 = vp_local[j, 0]
            vp1 = vp_local[j, 1]
            vp2 = vp_local[j, 2]
            if abs(vp0) > threshold or abs(vp1) > threshold or abs(vp2) > threshold:
                vp_rows[vp_cnt] = owner
                vp_cols[vp_cnt] = g
                vp_data[vp_cnt, 0] = vp0
                vp_data[vp_cnt, 1] = vp1
                vp_data[vp_cnt, 2] = vp2
                vp_cnt += 1
            wv = vw_local[j]
            if abs(wv) > threshold:
                if g == owner:
                    vw_diag += wv
                else:
                    vw_rows[vw_cnt] = owner
                    vw_cols[vw_cnt] = g
                    vw_data[vw_cnt] = wv
                    vw_cnt += 1
            if is_metric:
                for ki in range(n_keys):
                    m0 = mp_local[ki, j, 0]
                    m1 = mp_local[ki, j, 1]
                    m2 = mp_local[ki, j, 2]
                    if (
                        abs(m0) > threshold
                        or abs(m1) > threshold
                        or abs(m2) > threshold
                    ):
                        mp_rows[ki, mp_cnt[ki]] = owner
                        mp_cols[ki, mp_cnt[ki]] = g
                        mp_data[ki, mp_cnt[ki], 0] = m0
                        mp_data[ki, mp_cnt[ki], 1] = m1
                        mp_data[ki, mp_cnt[ki], 2] = m2
                        mp_cnt[ki] += 1
                    mwv = mw_local[ki, j]
                    if abs(mwv) > threshold:
                        mw_rows[ki, mw_cnt[ki]] = owner
                        mw_cols[ki, mw_cnt[ki]] = g
                        mw_data[ki, mw_cnt[ki]] = mwv
                        mw_cnt[ki] += 1
        if abs(vw_diag) > threshold:
            vw_rows[vw_cnt] = owner
            vw_cols[vw_cnt] = owner
            vw_data[vw_cnt] = vw_diag
            vw_cnt += 1
        vp_start[k + 1] = vp_cnt
        vw_start[k + 1] = vw_cnt
        for ki in range(n_keys):
            mp_start[ki, k + 1] = mp_cnt[ki]
            mw_start[ki, k + 1] = mw_cnt[ki]


if _NUMBA_AVAILABLE:
    _numba_jacobian_kernel = _nb.njit(
        cache=True, fastmath=False, parallel=False, nogil=True
    )(_numba_jacobian_kernel)


def _numba_flat_to_chunk_result(
    owner_indices,
    neighbor_map,
    vp_rows,
    vp_cols,
    vp_data,
    vp_start,
    vw_rows,
    vw_cols,
    vw_data,
    vw_start,
    mp_rows,
    mp_cols,
    mp_data,
    mp_start,
    mw_rows,
    mw_cols,
    mw_data,
    mw_start,
    metric_keys,
    K: int,
    n_keys: int,
) -> dict:
    vp_local_rows: dict[int, dict[int, np.ndarray]] = {}
    for k in range(K):
        cid = int(owner_indices[k])
        s = int(vp_start[k])
        e = int(vp_start[k + 1])
        if s < e:
            vp_local_rows[cid] = {
                int(g): np.array(row3, dtype=float, copy=True)
                for g, row3 in zip(vp_cols[s:e], vp_data[s:e], strict=True)
            }
    n_vw = int(vw_start[K])
    vw_loc_row = [int(x) for x in vw_rows[:n_vw]]
    vw_loc_col = [int(x) for x in vw_cols[:n_vw]]
    vw_loc_data = [float(x) for x in vw_data[:n_vw]]
    mp_loc_rows: dict[str, dict[int, dict[int, np.ndarray]]] = {
        key: {} for key in metric_keys
    }
    mw_loc_rows: dict[str, dict[int, dict[int, float]]] = {
        key: {} for key in metric_keys
    }
    for ki in range(n_keys):
        for k in range(K):
            cid = int(owner_indices[k])
            s = int(mp_start[ki, k])
            e = int(mp_start[ki, k + 1])
            if s < e:
                mp_loc_rows[metric_keys[ki]][cid] = {
                    int(g): np.array(row3, dtype=float, copy=True)
                    for g, row3 in zip(mp_cols[ki, s:e], mp_data[ki, s:e], strict=True)
                }
            s = int(mw_start[ki, k])
            e = int(mw_start[ki, k + 1])
            if s < e:
                mw_loc_rows[metric_keys[ki]][cid] = {
                    int(mw_cols[ki, j]): float(mw_data[ki, j]) for j in range(s, e)
                }
    return {
        "vp_rows": vp_local_rows,
        "vw_row": vw_loc_row,
        "vw_col": vw_loc_col,
        "vw_data": vw_loc_data,
        "mp_rows": mp_loc_rows,
        "mw_rows": mw_loc_rows,
    }


def _jacobian_cell_chunk_numba(
    cell_ids: list[int],
    payload,
    points_arr: np.ndarray,
    neighbor_sets: list[set[int]],
    metric_cell_ids: set[int],
    metric_keys: tuple[str, ...],
) -> dict | None:
    if not cell_ids:
        return None
    states: list = []
    packed_ids: list[int] = []
    for cid in cell_ids:
        state = _ensure_cell_state(
            payload=payload, cell_id=cid, compute_morphology=cid in metric_cell_ids
        )
        if state is not None:
            states.append(state)
            packed_ids.append(int(cid))
    if not states:
        return None
    return _numba_kernel_from_batched(
        pack_cell_states(states, metric_keys),
        packed_ids,
        neighbor_sets,
        points_arr,
        metric_cell_ids,
        metric_keys,
    )


def _numba_kernel_from_batched(
    batched,
    packed_ids: list[int],
    neighbor_sets: list[set[int]],
    points_arr: np.ndarray,
    metric_cell_ids: set[int],
    metric_keys: tuple[str, ...],
) -> dict | None:
    K = int(batched.owner_indices.shape[0])
    if K == 0 or len(batched.global_to_batch) != len(packed_ids):
        return None
    vertices = np.asarray(batched.vertices, dtype=float)
    valid_vertex = np.asarray(batched.valid_vertex, dtype=bool)
    volume_grad = np.asarray(batched.volume_grad_vertices, dtype=float)
    face_adjacent = np.asarray(batched.face_adjacent, dtype=np.int64)
    valid_face = np.asarray(batched.valid_face, dtype=bool)
    face_normals = np.asarray(batched.face_normals, dtype=float)
    owner_indices = np.asarray(batched.owner_indices, dtype=np.int64)
    Vmax = int(vertices.shape[1])
    Fmax = int(face_adjacent.shape[2])
    n_keys = len(metric_keys)
    n_loc = [len(neighbor_sets[int(cid)]) for cid in packed_ids]
    Nmax = max(n_loc)
    neighbor_map = np.full((K, Nmax), -1, dtype=np.int64)
    for k in range(K):
        row = sorted(neighbor_sets[int(packed_ids[k])])
        neighbor_map[k, : len(row)] = np.asarray(row, dtype=np.int64)
    face_local = np.full((K, Vmax, Fmax), -1, dtype=np.int64)
    owner_loc_cell = np.full(K, -1, dtype=np.int64)
    for k in range(K):
        nk = int(n_loc[k])
        if nk == 0:
            continue
        row = neighbor_map[k, :nk]
        adj_flat = face_adjacent[k].reshape(-1)
        idx = np.searchsorted(row, adj_flat)
        found = (idx < nk) & (adj_flat == row[np.minimum(idx, nk - 1)])
        face_local[k] = np.where(found, idx, -1).reshape(Vmax, Fmax)
        owner = int(owner_indices[k])
        oidx = int(np.searchsorted(row, owner))
        if oidx < nk and neighbor_map[k, oidx] == owner:
            owner_loc_cell[k] = oidx
    if metric_keys:
        morph_grads = [batched.morph_grad_vertices.get(key) for key in metric_keys]
        morph_grad_data = np.stack(
            [
                np.asarray(mg, dtype=float)
                if mg is not None
                else np.full((K, Vmax, 3), np.nan, dtype=float)
                for mg in morph_grads
            ],
            axis=0,
        )
        morph_valid = np.stack(
            [
                np.isfinite(mg).all(axis=-1)
                if mg is not None
                else np.zeros((K, Vmax), dtype=bool)
                for mg in morph_grads
            ],
            axis=0,
        )
    else:
        morph_grad_data = np.empty((0, K, Vmax, 3), dtype=float)
        morph_valid = np.empty((0, K, Vmax), dtype=bool)
    metric_mask = np.asarray([cid in metric_cell_ids for cid in packed_ids], dtype=bool)
    max_entries = max(1, K * Nmax)
    vp_rows = np.empty(max_entries, dtype=np.int64)
    vp_cols = np.empty(max_entries, dtype=np.int64)
    vp_data = np.empty((max_entries, 3), dtype=float)
    vp_start = np.zeros(K + 1, dtype=np.int64)
    vw_rows = np.empty(max_entries, dtype=np.int64)
    vw_cols = np.empty(max_entries, dtype=np.int64)
    vw_data = np.empty(max_entries, dtype=float)
    vw_start = np.zeros(K + 1, dtype=np.int64)
    mp_rows = np.empty((n_keys, max_entries), dtype=np.int64)
    mp_cols = np.empty((n_keys, max_entries), dtype=np.int64)
    mp_data = np.empty((n_keys, max_entries, 3), dtype=float)
    mp_start = np.zeros((n_keys, K + 1), dtype=np.int64)
    mw_rows = np.empty((n_keys, max_entries), dtype=np.int64)
    mw_cols = np.empty((n_keys, max_entries), dtype=np.int64)
    mw_data = np.empty((n_keys, max_entries), dtype=float)
    mw_start = np.zeros((n_keys, K + 1), dtype=np.int64)
    _numba_jacobian_kernel(
        vertices,
        valid_vertex,
        volume_grad,
        face_adjacent,
        valid_face,
        face_local,
        face_normals,
        neighbor_map,
        owner_loc_cell,
        owner_indices,
        np.asarray(points_arr, dtype=float),
        1e-18,
        metric_mask,
        morph_grad_data,
        morph_valid,
        vp_rows,
        vp_cols,
        vp_data,
        vp_start,
        vw_rows,
        vw_cols,
        vw_data,
        vw_start,
        mp_rows,
        mp_cols,
        mp_data,
        mp_start,
        mw_rows,
        mw_cols,
        mw_data,
        mw_start,
    )
    return _numba_flat_to_chunk_result(
        owner_indices,
        neighbor_map,
        vp_rows,
        vp_cols,
        vp_data,
        vp_start,
        vw_rows,
        vw_cols,
        vw_data,
        vw_start,
        mp_rows,
        mp_cols,
        mp_data,
        mp_start,
        mw_rows,
        mw_cols,
        mw_data,
        mw_start,
        metric_keys,
        K,
        n_keys,
    )


def _jacobian_worker_from_arrays(args: tuple) -> dict:
    (
        cell_ids,
        arr,
        pos_of,
        points_arr,
        weights_arr,
        domain_planes,
        neighbor_sets,
        metric_cell_ids,
        metric_keys,
        fallback_payload,
    ) = args
    try:
        from threadpoolctl import threadpool_limits as _tl
    except ImportError:
        _tl = None
    _limits_ctx = _tl(limits=1) if _tl is not None else contextlib.nullcontext()
    with _limits_ctx:
        try:
            r = _jacobian_cell_chunk_from_arrays(
                cell_ids,
                arr,
                pos_of,
                points_arr,
                weights_arr,
                domain_planes,
                neighbor_sets,
                metric_cell_ids,
                metric_keys,
            )
            if r is not None:
                return r
            return _jacobian_cell_chunk(
                cell_ids,
                fallback_payload,
                points_arr,
                neighbor_sets,
                metric_cell_ids,
                metric_keys,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            _logger.error(
                "Arrays Jacobian worker failed on cell range %d..%d",
                cell_ids[0] if cell_ids else -1,
                cell_ids[-1] if cell_ids else -1,
            )
            raise


def _jacobian_worker(args: tuple) -> dict:
    cell_ids, payload, points_arr, neighbor_sets, metric_cell_ids, metric_keys = args
    try:
        from threadpoolctl import threadpool_limits as _tl
    except ImportError:
        _tl = None
    _limits_ctx = _tl(limits=1) if _tl is not None else contextlib.nullcontext()
    with _limits_ctx:
        try:
            return _jacobian_cell_chunk(
                cell_ids,
                payload,
                points_arr,
                neighbor_sets,
                metric_cell_ids,
                metric_keys,
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            _logger.error(
                "Jacobian worker failed on cell range %d..%d",
                cell_ids[0] if cell_ids else -1,
                cell_ids[-1] if cell_ids else -1,
            )
            raise


def _jacobian_cell_chunk(
    cell_ids: list[int],
    payload,
    points_arr: np.ndarray,
    neighbor_sets: list[set[int]],
    metric_cell_ids: set[int],
    metric_keys: tuple[str, ...],
) -> dict:
    if _USE_NUMBA:
        try:
            result = _jacobian_cell_chunk_numba(
                cell_ids,
                payload,
                points_arr,
                neighbor_sets,
                metric_cell_ids,
                metric_keys,
            )
            if result is not None:
                return result
        except Exception:
            _logger.debug(
                "Numba sparse Jacobian chunk path failed; falling back to Python",
                exc_info=True,
            )
    vp_local_rows: dict[int, dict[int, np.ndarray]] = {}
    vw_loc_row: list[int] = []
    vw_loc_col: list[int] = []
    vw_loc_data: list[float] = []
    mp_loc_rows: dict[str, dict[int, dict[int, np.ndarray]]] = {
        key: {} for key in metric_keys
    }
    mw_loc_rows: dict[str, dict[int, dict[int, float]]] = {
        key: {} for key in metric_keys
    }
    for cell_id in cell_ids:
        state = _ensure_cell_state(
            payload=payload,
            cell_id=cell_id,
            compute_morphology=cell_id in metric_cell_ids,
        )
        if state is None:
            continue
        neighbor_list = sorted(neighbor_sets[cell_id])
        local_map: dict[int, int] = {g: loc for loc, g in enumerate(neighbor_list)}
        point_jac, weight_jac = _vertex_parameter_jacobians(
            cell_state=state, points=points_arr, cell_index_to_local=local_map
        )
        vgrad = np.asarray(state.volume_grad_vertices, dtype=float)
        vp_local = np.einsum("vo,vpoi->pi", vgrad, point_jac, dtype=float)
        vw_local = np.einsum("vo,vpo->p", vgrad, weight_jac, dtype=float)
        cell_vp: dict[int, np.ndarray] = {}
        vw_diag_val = 0.0
        for loc_j, global_j in enumerate(neighbor_list):
            val_3 = vp_local[loc_j]
            if np.any(np.abs(val_3) > 1e-18):
                cell_vp[global_j] = (
                    cell_vp.get(global_j, np.zeros(3, dtype=float)) + val_3
                )
            val_w = float(vw_local[loc_j])
            if abs(val_w) > 1e-18:
                if global_j == cell_id:
                    vw_diag_val += val_w
                else:
                    vw_loc_row.append(cell_id)
                    vw_loc_col.append(global_j)
                    vw_loc_data.append(val_w)
        if abs(vw_diag_val) > 1e-18:
            vw_loc_row.append(cell_id)
            vw_loc_col.append(cell_id)
            vw_loc_data.append(vw_diag_val)
        if cell_vp:
            vp_local_rows[cell_id] = cell_vp
        if cell_id in metric_cell_ids:
            for key in metric_keys:
                if key not in state.morphology_grad_vertices:
                    continue
                mgv = np.asarray(state.morphology_grad_vertices[key], dtype=float)
                mp_local = np.einsum("vo,vpoi->pi", mgv, point_jac, dtype=float)
                mw_local_val = np.einsum("vo,vpo->p", mgv, weight_jac, dtype=float)
                cell_mp: dict[int, np.ndarray] = {}
                cell_mw: dict[int, float] = {}
                for loc_j, global_j in enumerate(neighbor_list):
                    m3 = mp_local[loc_j]
                    if np.any(np.abs(m3) > 1e-18):
                        cell_mp[global_j] = (
                            cell_mp.get(global_j, np.zeros(3, dtype=float)) + m3
                        )
                    mw = float(mw_local_val[loc_j])
                    if abs(mw) > 1e-18:
                        cell_mw[global_j] = cell_mw.get(global_j, 0.0) + mw
                if cell_mp:
                    mp_loc_rows[key][cell_id] = cell_mp
                if cell_mw:
                    mw_loc_rows[key][cell_id] = cell_mw
    return {
        "vp_rows": vp_local_rows,
        "vw_row": vw_loc_row,
        "vw_col": vw_loc_col,
        "vw_data": vw_loc_data,
        "mp_rows": mp_loc_rows,
        "mw_rows": mw_loc_rows,
    }


def build_sparse_jacobian_from_snapshot(
    *,
    snapshot: DifferentiableGeometrySnapshot,
    points: np.ndarray,
    weights: np.ndarray,
    domain_spec: Mapping[str, object],
    real_mask: np.ndarray | None = None,
    metric_keys: tuple[str, ...] = MORPH_METRIC_KEYS,
    compute_cell_ids: set[int] | None = None,
    compute_metric_cell_ids: set[int] | None = None,
    inner_max_workers: int | None = None,
) -> DifferentiableGeometryJacobian:
    points_arr = np.asarray(points, dtype=float)
    weights_arr = np.asarray(weights, dtype=float).reshape(-1)
    payload = _ensure_payload(
        points=points_arr,
        weights=weights_arr,
        domain_spec=domain_spec,
        snapshot=snapshot,
        metric_keys=list(metric_keys),
        logger=_logger,
    )
    n_cells = int(len(points_arr))
    if compute_metric_cell_ids is None:
        metric_cell_ids = set(range(n_cells))
    else:
        metric_cell_ids = {
            int(idx) for idx in compute_metric_cell_ids if 0 <= int(idx) < n_cells
        }
    if compute_metric_cell_ids is None and real_mask is not None:
        mask = np.asarray(real_mask, dtype=bool).reshape(-1)
        if len(mask) == n_cells:
            metric_cell_ids = {int(idx) for idx in np.flatnonzero(mask)}
    neighbor_sets = _build_neighbor_sets(payload, n_cells, metric_cell_ids)
    vp_cells: list[int] = []
    vp_seeds: list[int] = []
    vp_vals: list[np.ndarray] = []
    vw_row: list[int] = []
    vw_col: list[int] = []
    vw_data: list[float] = []
    mp_cells: dict[str, list[int]] = {key: [] for key in metric_keys}
    mp_seeds: dict[str, list[int]] = {key: [] for key in metric_keys}
    mp_vals: dict[str, list[np.ndarray]] = {key: [] for key in metric_keys}
    mw_cells: dict[str, list[int]] = {key: [] for key in metric_keys}
    mw_seeds: dict[str, list[int]] = {key: [] for key in metric_keys}
    mw_vals: dict[str, list[float]] = {key: [] for key in metric_keys}
    if compute_cell_ids is None:
        all_cell_ids = list(range(n_cells))
    else:
        all_cell_ids = sorted(
            (int(i) for i in compute_cell_ids if 0 <= int(i) < n_cells)
        )
    metric_cell_ids.intersection_update(all_cell_ids)
    cpu_count = os.cpu_count() or 8
    n_workers = max(1, min((n_cells + 149) // 150, min(16, cpu_count)))
    if inner_max_workers is not None:
        n_workers = min(n_workers, max(1, int(inner_max_workers)))
    if n_cells < 500:
        n_workers = 1
    if n_workers <= 1:
        r = _jacobian_cell_chunk(
            all_cell_ids,
            payload,
            points_arr,
            neighbor_sets,
            metric_cell_ids,
            metric_keys,
        )
        _merge_chunk_result(
            r,
            vp_cells,
            vp_seeds,
            vp_vals,
            vw_row,
            vw_col,
            vw_data,
            mp_cells,
            mp_seeds,
            mp_vals,
            mw_cells,
            mw_seeds,
            mw_vals,
            metric_keys,
        )
    else:
        chunk_size = max(1, (len(all_cell_ids) + n_workers - 1) // n_workers)
        chunks: list[list[int]] = [
            all_cell_ids[i : i + chunk_size]
            for i in range(0, len(all_cell_ids), chunk_size)
        ]
        _logger.debug(
            "sparse Jacobian: %d cells → %d workers × ~%d cells/chunk",
            n_cells,
            n_workers,
            chunk_size,
        )
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    _jacobian_worker,
                    (
                        chunk,
                        payload,
                        points_arr,
                        neighbor_sets,
                        metric_cell_ids,
                        metric_keys,
                    ),
                )
                for chunk in chunks
            ]
            for future in as_completed(futures):
                r = future.result()
                _merge_chunk_result(
                    r,
                    vp_cells,
                    vp_seeds,
                    vp_vals,
                    vw_row,
                    vw_col,
                    vw_data,
                    mp_cells,
                    mp_seeds,
                    mp_vals,
                    mw_cells,
                    mw_seeds,
                    mw_vals,
                    metric_keys,
                )
    vw_csr = csr_matrix(
        (np.asarray(vw_data, dtype=float), (np.asarray(vw_row), np.asarray(vw_col))),
        shape=(n_cells, n_cells),
        dtype=float,
    )
    vp_table = _SparseRowTable.from_coo(
        n_cells,
        vp_cells,
        vp_seeds,
        np.vstack(vp_vals) if vp_vals else np.empty((0, 3), dtype=float),
    )
    mp_proxy: dict[str, _SparseRowTable] = {}
    for key in metric_keys:
        mp_proxy[key] = _SparseRowTable.from_coo(
            n_cells,
            mp_cells[key],
            mp_seeds[key],
            np.vstack(mp_vals[key]) if mp_vals[key] else np.empty((0, 3), dtype=float),
        )
    mw_proxy: dict[str, _SparseRowTable] = {}
    for key in metric_keys:
        mw_proxy[key] = _SparseRowTable.from_coo(
            n_cells, mw_cells[key], mw_seeds[key], np.asarray(mw_vals[key], dtype=float)
        )
    return DifferentiableGeometryJacobian(
        volume_wrt_points=vp_table,
        volume_wrt_weights=vw_csr,
        morphology_wrt_points=mp_proxy,
        morphology_wrt_weights=mw_proxy,
    )


def _neighbor_sets_from_arrays(
    arr: dict[str, np.ndarray], pos_of: np.ndarray, n_local: int
) -> list[set[int]]:
    face_ptrs = np.asarray(arr["face_ptrs"], dtype=np.int64)
    face_adjacent = np.asarray(arr["face_adjacent"], dtype=np.int64)
    pos_arr = np.asarray(pos_of, dtype=np.int64)
    neighbor_sets: list[set[int]] = [set() for _ in range(n_local)]
    for li in range(n_local):
        pos = int(pos_arr[li]) if li < len(pos_arr) else -1
        if pos < 0:
            continue
        s = neighbor_sets[li]
        s.add(li)
        for f in range(int(face_ptrs[pos]), int(face_ptrs[pos + 1])):
            adj = int(face_adjacent[f])
            if 0 <= adj < n_local:
                s.add(adj)
                neighbor_sets[adj].add(li)
    return neighbor_sets


def _jacobian_cell_chunk_from_arrays(
    cell_ids: list[int],
    arr: dict[str, np.ndarray],
    pos_of: np.ndarray,
    points_arr: np.ndarray,
    weights_arr: np.ndarray,
    domain_planes,
    neighbor_sets: list[set[int]],
    metric_cell_ids: set[int],
    metric_keys: tuple[str, ...],
) -> dict | None:
    if not cell_ids or not _USE_NUMBA:
        return None
    pos_arr = np.asarray(pos_of, dtype=np.int64)
    packed_ids = [
        int(cid)
        for cid in cell_ids
        if 0 <= int(cid) < len(pos_arr) and int(pos_arr[int(cid)]) >= 0
    ]
    if not packed_ids:
        return None
    metric_mask = np.zeros(len(points_arr), dtype=bool)
    for cid in metric_cell_ids:
        if 0 <= int(cid) < len(metric_mask):
            metric_mask[int(cid)] = True
    try:
        batched = pack_states_from_arrays(
            arr,
            pos_of,
            np.asarray(packed_ids, dtype=np.int64),
            metric_keys=metric_keys,
            metric_mask=metric_mask,
            points=points_arr,
            weights=weights_arr,
            domain_planes=domain_planes,
        )
        result = _numba_kernel_from_batched(
            batched, packed_ids, neighbor_sets, points_arr, metric_cell_ids, metric_keys
        )
        if result is not None:
            return result
    except Exception:
        _logger.debug(
            "Numba arrays sparse Jacobian chunk path failed; falling back to Python",
            exc_info=True,
        )
    return None


def build_sparse_jacobian_from_arrays(
    *,
    arr: dict[str, np.ndarray],
    pos_of: np.ndarray,
    points: np.ndarray,
    weights: np.ndarray,
    domain_spec: Mapping[str, object],
    real_mask: np.ndarray | None = None,
    metric_keys: tuple[str, ...] = MORPH_METRIC_KEYS,
    compute_cell_ids: set[int] | None = None,
    compute_metric_cell_ids: set[int] | None = None,
    inner_max_workers: int | None = None,
) -> DifferentiableGeometryJacobian:
    points_arr = np.asarray(points, dtype=float)
    weights_arr = np.asarray(weights, dtype=float).reshape(-1)
    n_cells = int(len(points_arr))
    if compute_metric_cell_ids is None:
        metric_cell_ids = set(range(n_cells))
    else:
        metric_cell_ids = {
            int(idx) for idx in compute_metric_cell_ids if 0 <= int(idx) < n_cells
        }
    if compute_metric_cell_ids is None and real_mask is not None:
        mask = np.asarray(real_mask, dtype=bool).reshape(-1)
        if len(mask) == n_cells:
            metric_cell_ids = {int(idx) for idx in np.flatnonzero(mask)}
    neighbor_sets = _neighbor_sets_from_arrays(arr, pos_of, n_cells)
    vp_cells: list[int] = []
    vp_seeds: list[int] = []
    vp_vals: list[np.ndarray] = []
    vw_row: list[int] = []
    vw_col: list[int] = []
    vw_data: list[float] = []
    mp_cells: dict[str, list[int]] = {key: [] for key in metric_keys}
    mp_seeds: dict[str, list[int]] = {key: [] for key in metric_keys}
    mp_vals: dict[str, list[np.ndarray]] = {key: [] for key in metric_keys}
    mw_cells: dict[str, list[int]] = {key: [] for key in metric_keys}
    mw_seeds: dict[str, list[int]] = {key: [] for key in metric_keys}
    mw_vals: dict[str, list[float]] = {key: [] for key in metric_keys}
    if compute_cell_ids is None:
        all_cell_ids = list(range(n_cells))
    else:
        all_cell_ids = sorted(
            (int(i) for i in compute_cell_ids if 0 <= int(i) < n_cells)
        )
    metric_cell_ids.intersection_update(all_cell_ids)
    cpu_count = os.cpu_count() or 8
    n_workers = max(1, min((n_cells + 149) // 150, min(16, cpu_count)))
    if inner_max_workers is not None:
        n_workers = min(n_workers, max(1, int(inner_max_workers)))
    if n_cells < 500:
        n_workers = 1
    _fallback_payload = None

    def _ensure_fallback_payload():
        nonlocal _fallback_payload
        if _fallback_payload is None:
            from laguerre_core.tessellation._batched_geometry import _CellArraysView
            from laguerre_core.tessellation._geo_snapshot_build import (
                _domain_planes_from_spec,
            )
            from laguerre_core.tessellation._geo_types import _AnalyticGeometryPayload

            pos_arr = np.asarray(pos_of, dtype=np.int64)
            volumes_arr = np.asarray(arr["volumes"], dtype=float)
            cells: list[object | None] = [None] * n_cells
            for li in range(n_cells):
                p = int(pos_arr[li]) if li < len(pos_arr) else -1
                if p >= 0:
                    cells[li] = _CellArraysView(
                        cell_id=li, volume=float(volumes_arr[p]), arr=arr, pos=p
                    )
            _fallback_payload = _AnalyticGeometryPayload(
                points=points_arr.copy(),
                weights=weights_arr.copy(),
                domain_spec=dict(domain_spec),
                metric_keys=tuple(metric_keys),
                cells_by_id=tuple(cells),
                domain_planes=_domain_planes_from_spec(domain_spec),
                cell_states=[None] * n_cells,
            )
        return _fallback_payload

    from laguerre_core.tessellation._geo_snapshot_build import _domain_planes_from_spec

    domain_planes = _domain_planes_from_spec(domain_spec)
    fallback_payload = _ensure_fallback_payload()

    def _chunk_via_arrays(chunk: list[int]) -> dict:
        r = _jacobian_cell_chunk_from_arrays(
            chunk,
            arr,
            pos_of,
            points_arr,
            weights_arr,
            domain_planes,
            neighbor_sets,
            metric_cell_ids,
            metric_keys,
        )
        if r is not None:
            return r
        return _jacobian_cell_chunk(
            chunk,
            fallback_payload,
            points_arr,
            neighbor_sets,
            metric_cell_ids,
            metric_keys,
        )

    if n_workers <= 1:
        _merge_chunk_result(
            _chunk_via_arrays(all_cell_ids),
            vp_cells,
            vp_seeds,
            vp_vals,
            vw_row,
            vw_col,
            vw_data,
            mp_cells,
            mp_seeds,
            mp_vals,
            mw_cells,
            mw_seeds,
            mw_vals,
            metric_keys,
        )
    else:
        chunk_size = max(1, (len(all_cell_ids) + n_workers - 1) // n_workers)
        chunks: list[list[int]] = [
            all_cell_ids[i : i + chunk_size]
            for i in range(0, len(all_cell_ids), chunk_size)
        ]
        _logger.debug(
            "sparse Jacobian (arrays): %d cells → %d workers × ~%d cells/chunk",
            n_cells,
            n_workers,
            chunk_size,
        )
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(
                    _jacobian_worker_from_arrays,
                    (
                        chunk,
                        arr,
                        pos_of,
                        points_arr,
                        weights_arr,
                        domain_planes,
                        neighbor_sets,
                        metric_cell_ids,
                        metric_keys,
                        fallback_payload,
                    ),
                )
                for chunk in chunks
            ]
            for future in as_completed(futures):
                r = future.result()
                _merge_chunk_result(
                    r,
                    vp_cells,
                    vp_seeds,
                    vp_vals,
                    vw_row,
                    vw_col,
                    vw_data,
                    mp_cells,
                    mp_seeds,
                    mp_vals,
                    mw_cells,
                    mw_seeds,
                    mw_vals,
                    metric_keys,
                )
    vw_csr = csr_matrix(
        (np.asarray(vw_data, dtype=float), (np.asarray(vw_row), np.asarray(vw_col))),
        shape=(n_cells, n_cells),
        dtype=float,
    )
    vp_table = _SparseRowTable.from_coo(
        n_cells,
        vp_cells,
        vp_seeds,
        np.vstack(vp_vals) if vp_vals else np.empty((0, 3), dtype=float),
    )
    mp_proxy: dict[str, _SparseRowTable] = {}
    for key in metric_keys:
        mp_proxy[key] = _SparseRowTable.from_coo(
            n_cells,
            mp_cells[key],
            mp_seeds[key],
            np.vstack(mp_vals[key]) if mp_vals[key] else np.empty((0, 3), dtype=float),
        )
    mw_proxy: dict[str, _SparseRowTable] = {}
    for key in metric_keys:
        mw_proxy[key] = _SparseRowTable.from_coo(
            n_cells, mw_cells[key], mw_seeds[key], np.asarray(mw_vals[key], dtype=float)
        )
    return DifferentiableGeometryJacobian(
        volume_wrt_points=vp_table,
        volume_wrt_weights=vw_csr,
        morphology_wrt_points=mp_proxy,
        morphology_wrt_weights=mw_proxy,
    )


def make_sparse_geogram_jacobian_evaluator(
    *,
    metrics: tuple[str, ...] = MORPH_METRIC_KEYS,
    logger: logging.Logger | None = None,
):
    metric_keys = tuple((str(m) for m in metrics))

    def _jacobian(
        *,
        points: np.ndarray,
        weights: np.ndarray,
        domain_spec: Mapping[str, object],
        snapshot: DifferentiableGeometrySnapshot,
        real_mask: np.ndarray | None = None,
    ) -> DifferentiableGeometryJacobian:
        return build_sparse_jacobian_from_snapshot(
            snapshot=snapshot,
            points=points,
            weights=weights,
            domain_spec=domain_spec,
            real_mask=real_mask,
            metric_keys=metric_keys,
        )

    return _jacobian
