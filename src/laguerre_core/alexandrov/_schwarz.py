from __future__ import annotations
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import numpy as np

__all__ = [
    "SchwarzConfig",
    "SchwarzReport",
    "SchwarzPreconditioner",
    "build_clusters",
    "build_clusters_from_jacobian",
    "build_schwarz_preconditioner",
    "solve_schwarz",
]
from laguerre_core.alexandrov._diagnostics import _volume_metrics
from laguerre_core.alexandrov._jacobian import _polygon_area_3d
from laguerre_core.alexandrov._validation import _cells_to_snapshot, _normalize_weights
from laguerre_core.contracts.protocols import EPS

TessellationFn = Callable[..., Sequence[object]]


@dataclass
class SchwarzConfig:
    max_iterations: int = 10
    rms_rel_tolerance: float = 0.001
    max_abs_rel_tolerance: float = 0.005
    absolute_volume_tolerance: float = 0.001
    damping: float = 0.0
    damping_min: float = 1e-06
    min_internal_face_area: float = 1e-10
    relaxation: float = 1.0
    max_weight_delta: float = 5000.0
    max_shared_fraction: float = 0.5
    verbose: bool = False


@dataclass
class SchwarzReport:
    iteration: int
    rms_rel_error: float
    max_abs_rel_error: float
    objective: float
    shared_virtual_count: int
    avg_cluster_size: float
    max_cluster_size: int
    max_weight_delta: float


def build_clusters(
    *, cells: Sequence[object], n_total: int, is_real: np.ndarray, points: np.ndarray
) -> tuple[list[np.ndarray], dict[int, list[int]]]:
    is_real_arr = np.asarray(is_real, dtype=bool)
    if len(is_real_arr) != n_total:
        raise ValueError(f"is_real length {len(is_real_arr)} != n_total {n_total}")
    points_arr = np.asarray(points, dtype=float)
    if points_arr.shape != (n_total, 3):
        raise ValueError(f"points shape {points_arr.shape} != ({n_total}, 3)")
    real_indices = np.flatnonzero(is_real_arr).astype(int)
    n_real = int(len(real_indices))
    if n_real == 0:
        raise ValueError("No real particles found in is_real mask")
    neighbour_sets: list[set[int]] = [set() for _ in range(n_total)]
    for cell in cells:
        if cell is None:
            continue
        cell_id = int(getattr(cell, "id", -1))
        if cell_id < 0 or cell_id >= n_total:
            continue
        for face in list(getattr(cell, "faces", []) or []):
            adj = int(
                face.get("adjacent_cell", -1)
                if isinstance(face, dict)
                else getattr(face, "adjacent_cell", -1)
            )
            if adj < 0 or adj >= n_total or adj == cell_id:
                continue
            if cell_id < adj:
                neighbour_sets[cell_id].add(adj)
                neighbour_sets[adj].add(cell_id)
    real_set = {int(r) for r in real_indices}
    exclusive_map: dict[int, int] = {}
    shared_map: dict[int, list[int]] = {}
    isolated_virtuals: list[int] = []
    for v in range(n_total):
        if is_real_arr[v]:
            continue
        real_neighbours = neighbour_sets[v] & real_set
        n_rn = len(real_neighbours)
        if n_rn == 0:
            isolated_virtuals.append(v)
        elif n_rn == 1:
            exclusive_map[v] = int(next(iter(real_neighbours)))
        else:
            shared_map[v] = sorted(real_neighbours)
    iso_by_real: dict[int, list[int]] = {int(r): [] for r in real_indices}
    for v in isolated_virtuals:
        dists = np.linalg.norm(points_arr[real_indices] - points_arr[v], axis=1)
        nearest = int(real_indices[int(np.argmin(dists))])
        iso_by_real[nearest].append(v)
    clusters: list[np.ndarray] = []
    for r in real_indices:
        members = [int(r)]
        for v, owner in exclusive_map.items():
            if owner == int(r):
                members.append(v)
        for v, owners in shared_map.items():
            if int(r) in owners:
                members.append(v)
        members.extend(iso_by_real.get(int(r), []))
        clusters.append(np.array(sorted(members), dtype=int))
    return (clusters, shared_map)


def build_clusters_from_jacobian(
    *, jacobian: object, is_real: np.ndarray
) -> tuple[list[np.ndarray], dict[int, list[int]]]:
    from scipy.sparse import csr_matrix, issparse

    if not issparse(jacobian):
        raise ValueError("jacobian must be a sparse matrix")
    n_total = jacobian.shape[0]
    if jacobian.shape[1] != n_total:
        raise ValueError("jacobian must be square")
    is_real_arr = np.asarray(is_real, dtype=bool)
    if len(is_real_arr) != n_total:
        raise ValueError(f"is_real length {len(is_real_arr)} != n_total {n_total}")
    real_indices = np.flatnonzero(is_real_arr).astype(int)
    n_real = int(len(real_indices))
    if n_real == 0:
        raise ValueError("No real particles found in is_real mask")
    real_set = {int(r) for r in real_indices}
    j_csr = jacobian.tocsr() if hasattr(jacobian, "tocsr") else csr_matrix(jacobian)
    neighbour_sets: list[set[int]] = [set() for _ in range(n_total)]
    for i in range(n_total):
        row_start = j_csr.indptr[i]
        row_end = j_csr.indptr[i + 1]
        for idx in range(row_start, row_end):
            j = int(j_csr.indices[idx])
            if i != j:
                neighbour_sets[i].add(j)
                neighbour_sets[j].add(i)
    exclusive_map: dict[int, int] = {}
    shared_map: dict[int, list[int]] = {}
    isolated_virtuals: list[int] = []
    for v in range(n_total):
        if is_real_arr[v]:
            continue
        real_neighbours = neighbour_sets[v] & real_set
        n_rn = len(real_neighbours)
        if n_rn == 0:
            isolated_virtuals.append(v)
        elif n_rn == 1:
            exclusive_map[v] = int(next(iter(real_neighbours)))
        else:
            shared_map[v] = sorted(real_neighbours)
    iso_by_real: dict[int, list[int]] = {int(r): [] for r in real_indices}
    if isolated_virtuals:
        from collections import deque

        distance = np.full(n_total, -1, dtype=int)
        owner = np.full(n_total, -1, dtype=int)
        q: deque = deque()
        for r in real_indices:
            r = int(r)
            distance[r] = 0
            owner[r] = r
            q.append(r)
        pending = set(isolated_virtuals)
        while q and pending:
            u = q.popleft()
            for w in neighbour_sets[u]:
                if distance[w] < 0:
                    distance[w] = distance[u] + 1
                    owner[w] = owner[u]
                    if w in pending:
                        pending.discard(w)
                    q.append(w)
        for v in isolated_virtuals:
            r_owner = int(owner[v])
            if r_owner < 0:
                r_owner = int(real_indices[0])
            iso_by_real[r_owner].append(v)
    cluster_members: dict[int, list[int]] = {int(r): [int(r)] for r in real_indices}
    for v, owner in exclusive_map.items():
        cluster_members[owner].append(v)
    for v, owners in shared_map.items():
        for r in owners:
            cluster_members[r].append(v)
    for r, iso_list in iso_by_real.items():
        cluster_members[r].extend(iso_list)
    clusters = [
        np.array(sorted(members), dtype=int) for members in cluster_members.values()
    ]
    _max_cluster = 50
    _split_clusters = []
    for c in clusters:
        if len(c) <= _max_cluster:
            _split_clusters.append(c)
        else:
            real_seed = int(c[0])
            virtuals = c[1:]
            for start in range(0, len(virtuals), _max_cluster - 1):
                chunk = np.concatenate(
                    [[real_seed], virtuals[start : start + _max_cluster - 1]]
                )
                _split_clusters.append(np.array(sorted(chunk), dtype=int))
    clusters = _split_clusters
    return (clusters, shared_map)


def _build_cluster_jacobian(
    *,
    cluster_members: np.ndarray,
    cells: Sequence[object],
    points: np.ndarray,
    min_internal_face_area: float = 1e-10,
) -> np.ndarray:
    members = np.asarray(cluster_members, dtype=int)
    m = int(len(members))
    if m == 0:
        return np.zeros((0, 0), dtype=float)
    global_to_local: dict[int, int] = {int(g): loc for loc, g in enumerate(members)}
    member_set = set(global_to_local.keys())
    j = np.zeros((m, m), dtype=float)
    points_arr = np.asarray(points, dtype=float)
    for cell in cells:
        if cell is None:
            continue
        cell_id = int(getattr(cell, "id", -1))
        if cell_id not in member_set:
            continue
        i_loc = global_to_local[cell_id]
        vertices = getattr(cell, "vertices", None)
        if vertices is None:
            continue
        if not isinstance(vertices, np.ndarray):
            vertices = np.asarray(vertices, dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            continue
        for face in list(getattr(cell, "faces", []) or []):
            adj = int(
                face.get("adjacent_cell", -1)
                if isinstance(face, dict)
                else getattr(face, "adjacent_cell", -1)
            )
            if adj < 0:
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
            distance = float(np.linalg.norm(points_arr[adj] - points_arr[cell_id]))
            if distance <= EPS:
                continue
            coeff = area / (2.0 * distance)
            if adj in member_set:
                j_loc = global_to_local[adj]
                if j_loc <= i_loc:
                    continue
                j[i_loc, i_loc] += coeff
                j[j_loc, j_loc] += coeff
                j[i_loc, j_loc] -= coeff
                j[j_loc, i_loc] -= coeff
            else:
                j[i_loc, i_loc] += coeff
    return j


def _solve_cluster_newton(
    *, J_local: np.ndarray, residual: np.ndarray, damping: float = 0.0
) -> np.ndarray:
    m = int(len(residual))
    if m <= 1:
        return np.zeros(m, dtype=float)
    j = np.asarray(J_local, dtype=float)
    r = np.asarray(residual, dtype=float)
    d = float(damping)
    if d <= 0.0:
        d = max(float(np.max(np.abs(np.diag(j)))), EPS) * 0.0001
    j_reduced = j[:-1, :-1] + d * np.eye(m - 1, dtype=float)
    r_reduced = r[:-1]
    try:
        delta_reduced = np.linalg.solve(j_reduced, r_reduced)
    except np.linalg.LinAlgError:
        delta_reduced = np.linalg.lstsq(j_reduced, r_reduced, rcond=None)[0]
    delta = np.zeros(m, dtype=float)
    delta[:-1] = delta_reduced
    delta -= float(np.mean(delta))
    return delta


def solve_schwarz(
    *,
    cells: Sequence[object],
    points: np.ndarray,
    target_volumes: np.ndarray,
    initial_weights: np.ndarray,
    domain_spec: dict,
    is_real: np.ndarray,
    config: SchwarzConfig | None = None,
    tessellation_fn: TessellationFn | None = None,
    logger: logging.Logger | None = None,
) -> dict:
    cfg = config or SchwarzConfig()
    log = logger or logging.getLogger(__name__)
    if tessellation_fn is None:
        from laguerre_core.tessellation.tessellation_backend import (
            run_geogram_tessellation as _run,
        )

        tessellation_fn = _run
    n_total = int(len(target_volumes))
    points_arr = np.asarray(points, dtype=float)
    target = np.asarray(target_volumes, dtype=float)
    weights = _normalize_weights(np.asarray(initial_weights, dtype=float).copy())
    is_real_arr = np.asarray(is_real, dtype=bool)
    real_mask = is_real_arr
    current_cells = list(cells)
    current_snapshot = _cells_to_snapshot(cells=current_cells, count=n_total)
    current_volumes = current_snapshot.volumes.copy()
    clusters, shared_map = build_clusters(
        cells=current_cells, n_total=n_total, is_real=is_real_arr, points=points_arr
    )
    n_virtual = int(np.sum(~is_real_arr))
    shared_fraction = len(shared_map) / max(n_virtual, 1)
    if shared_fraction > float(cfg.max_shared_fraction):
        log.warning(
            "Schwarz: %.1f%% virtuals are shared (threshold %.1f%%). Cluster coupling may be too strong for Additive Schwarz — consider global Newton instead.",
            100.0 * shared_fraction,
            100.0 * float(cfg.max_shared_fraction),
        )
    if cfg.verbose:
        sizes = [len(c) for c in clusters]
        log.info(
            "Schwarz: %d clusters, size [%d, %d] mean=%.1f, %d shared virtuals (%.1f%%)",
            len(clusters),
            min(sizes),
            max(sizes),
            float(np.mean(sizes)),
            len(shared_map),
            100.0 * shared_fraction,
        )
    reports: list[SchwarzReport] = []
    status = "max_iterations"
    for iteration in range(int(cfg.max_iterations)):
        cluster_weights: list[np.ndarray] = []
        for cluster in clusters:
            j_local = _build_cluster_jacobian(
                cluster_members=cluster,
                cells=current_cells,
                points=points_arr,
                min_internal_face_area=float(cfg.min_internal_face_area),
            )
            r_local = target[cluster] - current_volumes[cluster]
            delta_k = _solve_cluster_newton(
                J_local=j_local, residual=r_local, damping=float(cfg.damping)
            )
            w_k = weights[cluster] + delta_k
            cluster_weights.append(w_k)
        proposal_sum = np.zeros(n_total, dtype=float)
        proposal_count = np.zeros(n_total, dtype=int)
        for cluster, w_k in zip(clusters, cluster_weights, strict=True):
            for loc, g in enumerate(cluster):
                v = int(g)
                proposal_sum[v] += w_k[loc]
                proposal_count[v] += 1
        w_new = weights.copy()
        active = proposal_count > 0
        w_new[active] = proposal_sum[active] / proposal_count[active].astype(float)
        if float(cfg.relaxation) < 1.0:
            omega = float(cfg.relaxation)
            w_new = (1.0 - omega) * weights + omega * w_new
        dw = w_new - weights
        dw_norm = float(np.linalg.norm(dw))
        max_dw_cfg = float(cfg.max_weight_delta)
        if max_dw_cfg > 0 and dw_norm > max_dw_cfg:
            dw = dw * (max_dw_cfg / dw_norm)
            w_new = weights + dw
        w_new = _normalize_weights(w_new)
        try:
            current_cells = list(
                tessellation_fn(
                    points=points_arr,
                    weights=w_new,
                    domain_spec=domain_spec,
                    logger=log,
                )
            )
        except (ValueError, RuntimeError) as exc:
            log.warning("Schwarz iter %d: tessellation failed: %s", iteration, exc)
            status = "tessellation_failed"
            break
        current_snapshot = _cells_to_snapshot(cells=current_cells, count=n_total)
        current_volumes = current_snapshot.volumes.copy()
        metrics = _volume_metrics(target[real_mask], current_volumes[real_mask])
        max_dw = float(np.max(np.abs(w_new - weights)))
        cluster_sizes = [len(c) for c in clusters]
        reports.append(
            SchwarzReport(
                iteration=int(iteration),
                rms_rel_error=float(metrics["rms_rel_error"]),
                max_abs_rel_error=float(metrics["max_abs_rel_error"]),
                objective=float(metrics["objective"]),
                shared_virtual_count=int(len(shared_map)),
                avg_cluster_size=float(np.mean(cluster_sizes))
                if cluster_sizes
                else 0.0,
                max_cluster_size=int(max(cluster_sizes)) if cluster_sizes else 0,
                max_weight_delta=float(max_dw),
            )
        )
        if cfg.verbose:
            log.info(
                "Schwarz %2d: rms=%.4f max_rel=%.4f obj=%.4f max_dw=%.2f",
                iteration,
                metrics["rms_rel_error"],
                metrics["max_abs_rel_error"],
                metrics["objective"],
                max_dw,
            )
        weights = w_new
        if (
            metrics["rms_rel_error"] <= float(cfg.rms_rel_tolerance)
            and metrics["max_abs_rel_error"] <= float(cfg.max_abs_rel_tolerance)
            and (
                metrics["max_abs_volume_error"] <= float(cfg.absolute_volume_tolerance)
            )
        ):
            status = "converged"
            break
    return {
        "status": status,
        "final_weights": weights,
        "final_volumes": current_volumes,
        "iterations": int(len(reports)),
        "reports": reports,
        "clusters": clusters,
        "shared_map": shared_map,
        "final_metrics": _volume_metrics(target[real_mask], current_volumes[real_mask]),
    }


from laguerre_core.alexandrov._schwarz_preconditioner import (
    SchwarzPreconditioner,
    build_schwarz_preconditioner,
)
