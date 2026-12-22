from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.spatial import ConvexHull, QhullError

__all__ = ["halfspace_polytope_volume", "witness_body_ledger"]
_DET_REL_TOL = 1e-12
_INEQ_REL_TOL = 1e-09


def halfspace_polytope_volume(halfspaces: np.ndarray) -> float:
    hs = np.asarray(halfspaces, dtype=float)
    if hs.ndim != 2 or hs.shape[1] != 4 or len(hs) < 4:
        return 0.0
    nrm, off = (hs[:, :3], hs[:, 3])
    scale = max(1.0, float(np.abs(nrm).max()), float(np.abs(off).max()))
    tri = np.array(list(combinations(range(len(nrm)), 3)), dtype=np.int64)
    mat, r = (nrm[tri], off[tri])
    keep = np.abs(np.linalg.det(mat)) > _DET_REL_TOL * scale**3
    if not keep.any():
        return 0.0
    x = np.linalg.solve(mat[keep], r[keep][..., None])[..., 0]
    inside = np.all(x @ nrm.T <= off + _INEQ_REL_TOL * scale, axis=1)
    pts = np.unique(x[inside], axis=0)
    if len(pts) < 4:
        return 0.0
    try:
        return float(ConvexHull(pts).volume)
    except QhullError:
        return 0.0


def witness_body_ledger(
    obstacles,
    free,
    clip,
    *,
    want: float | None = None,
    omega: float | None = None,
    max_bodies: int = 8,
    max_cells_per_body: int = 512,
    body_ids: np.ndarray | None = None,
) -> dict:
    nominal = np.asarray(obstacles.volume, dtype=float)
    n = int(obstacles.n)
    pair_body = np.asarray(clip.pair_body, dtype=np.int64)
    kernel_taken = (
        np.bincount(
            pair_body, weights=np.asarray(clip.pair_volume, dtype=float), minlength=n
        )
        if len(pair_body)
        else np.zeros(n, dtype=float)
    )
    cell_vol = np.asarray(free.volume, dtype=float)
    if omega is None:
        omega = float(want) + float(nominal.sum()) if want is not None else None
    else:
        omega = float(omega)
    tiling_rel = (float(cell_vol.sum()) - omega) / omega if omega else 0.0
    out: dict = {
        "n_bodies": n,
        "n_poly": int(np.asarray(obstacles.kind).sum()),
        "max_bodies": int(max_bodies),
        "omega_used": omega,
        "tiling_rel": float(tiling_rel),
        "tiling_deficit_rel": float(max(-tiling_rel, 0.0)),
        "body_ids": [],
        "n_cells_scanned": 0,
        "n_ellipsoid_skipped": 0,
        "nominal_rel_max": 0.0,
        "kernel_taken_rel_max": 0.0,
        "witness_taken_rel_max": 0.0,
        "kernel_vs_witness_over_rel_max": 0.0,
        "kernel_vs_witness_under_rel_max": 0.0,
        "per_body": [],
    }
    if n == 0 or len(nominal) == 0:
        return out
    poly = np.flatnonzero(np.asarray(obstacles.kind) == 1)
    if body_ids is not None:
        chosen = np.asarray(
            [
                int(j)
                for j in np.atleast_1d(body_ids)
                if int(obstacles.kind[int(j)]) == 1
            ],
            dtype=np.int64,
        )
    elif len(poly) == 0:
        chosen = np.empty(0, dtype=np.int64)
    else:
        dev = np.abs(kernel_taken[poly] - nominal[poly])
        chosen = poly[np.lexsort((poly, -dev))][: int(max_bodies)]
    out["n_ellipsoid_skipped"] = int(n - len(poly))
    center = np.asarray(obstacles.center, dtype=float)
    reach = np.asarray(obstacles.reach_radius, dtype=float)
    free_cen = np.asarray(free.centroid, dtype=float)
    free_rad = np.asarray(free.radius, dtype=float)
    for j in chosen.tolist():
        a_body, b_body = obstacles.body_halfspaces(j)
        body_verts, _ = obstacles.body_mesh(j)
        try:
            hull_vol = float(ConvexHull(body_verts).volume)
        except QhullError:
            hull_vol = float("nan")
        nom = float(nominal[j])
        rel_nom = abs(hull_vol - nom) / nom if nom > 0.0 else 0.0
        out["nominal_rel_max"] = max(out["nominal_rel_max"], rel_nom)
        dist = np.linalg.norm(free_cen - center[j], axis=1)
        cand = np.flatnonzero(dist <= free_rad + reach[j] * (1.0 + 1e-09))
        if len(cand) > int(max_cells_per_body):
            cand = cand[np.lexsort((cand, dist[cand]))][: int(max_cells_per_body)]
        cell_ptr = np.asarray(free.cell_ptr, dtype=np.int64)
        face_n = np.asarray(free.face_normal, dtype=float)
        face_d = np.asarray(free.face_rhs, dtype=float)
        body_hs = np.hstack([a_body, b_body[:, None]])
        w = 0.0
        for i in cand.tolist():
            lo, hi = (int(cell_ptr[i]), int(cell_ptr[i + 1]))
            hs = np.vstack([np.hstack([face_n[lo:hi], face_d[lo:hi, None]]), body_hs])
            w += halfspace_polytope_volume(hs)
        out["n_cells_scanned"] += int(len(cand))
        rel_w = (w - nom) / nom if nom > 0.0 else 0.0
        rel_k = (float(kernel_taken[j]) - nom) / nom if nom > 0.0 else 0.0
        over = (float(kernel_taken[j]) - w) / nom if nom > 0.0 else 0.0
        out["kernel_taken_rel_max"] = max(out["kernel_taken_rel_max"], abs(rel_k))
        out["witness_taken_rel_max"] = max(out["witness_taken_rel_max"], abs(rel_w))
        out["kernel_vs_witness_over_rel_max"] = max(
            out["kernel_vs_witness_over_rel_max"], over
        )
        out["kernel_vs_witness_under_rel_max"] = max(
            out["kernel_vs_witness_under_rel_max"], -over
        )
        out["body_ids"].append(int(j))
        out["per_body"].append(
            {
                "body": int(j),
                "nominal_mm3": nom,
                "hull_mm3": hull_vol,
                "kernel_taken_mm3": float(kernel_taken[j]),
                "witness_taken_mm3": float(w),
                "kernel_rel": float(rel_k),
                "witness_rel": float(rel_w),
                "kernel_minus_witness_rel": float(over),
                "n_cells": int(len(cand)),
            }
        )
    return out
