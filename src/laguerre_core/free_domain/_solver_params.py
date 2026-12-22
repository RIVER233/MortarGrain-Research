from __future__ import annotations
import time
from collections.abc import Mapping
import numpy as np

__all__ = ["recommend_solver_params", "sigma2_from_jacobian", "measure_pack"]
SIGMA2_FALLBACK_C = 56.0


def sigma2_from_jacobian(jacobian, k: int = 3) -> float:
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh

    jac = jacobian.tocsr()
    n = int(jac.shape[0])
    d = np.abs(jac.diagonal())
    d[d == 0.0] = 1.0
    s = 1.0 / np.sqrt(d)
    scaled = (diags(s) @ jac @ diags(s)).tocsr()
    kk = int(min(max(k + 2, 4), max(2, n - 1)))
    vals = np.sort(
        eigsh(
            scaled,
            k=kk,
            which="SA",
            tol=1e-08,
            maxiter=40000,
            ncv=min(n, max(2 * kk + 1, 20)),
            return_eigenvectors=False,
        )
    )
    floor = 1e-10 * max(float(np.abs(vals).max()), 1.0)
    nz = vals[vals > floor]
    return float(nz[0]) if nz.size else 0.0


def recommend_solver_params(
    *,
    targets: np.ndarray,
    base_volumes: np.ndarray,
    span: float = 1.0,
    sigma2: float | None = None,
    rho: float = 0.1,
    rms_goal: float = 0.0001,
    domain_edge: float | None = None,
    max_cell_eq_diameter: float | None = None,
) -> dict:
    tgt = np.asarray(targets, dtype=float)
    tgt = tgt[tgt > 0.0]
    if tgt.size == 0:
        raise ValueError("targets must contain positive volumes")
    v_typ = float(np.median(tgt))
    l_typ = float((3.0 * v_typ / (4.0 * np.pi)) ** (1.0 / 3.0))
    base = np.asarray(base_volumes, dtype=float)
    rel = np.abs(base - np.asarray(targets, dtype=float)) / np.asarray(
        targets, dtype=float
    )
    rms_base = float(np.sqrt((rel**2).mean())) if len(rel) else 1.0
    sigma2_used = float(sigma2) if sigma2 is not None else 0.0
    sigma2_fallback = None
    if domain_edge:
        sigma2_fallback = SIGMA2_FALLBACK_C * l_typ**3 / float(domain_edge) ** 2
        if sigma2_used <= 0.0:
            sigma2_used = sigma2_fallback
    span_mult = max(1.0, min(2.5, 1.0 + 0.5 * np.log10(max(float(span), 1.0))))
    stages = int(
        min(
            32,
            max(
                8,
                np.ceil(
                    1.5 * np.log10(max(rms_base, 1e-06) / float(rms_goal)) * span_mult
                ),
            ),
        )
    )
    damp_initial = 2.0 * l_typ * l_typ
    return {
        "L_typ_radius_mm": l_typ,
        "median_cell_volume_mm3": v_typ,
        "rms_base_at_w0": rms_base,
        "span": float(span),
        "span_mult": float(span_mult),
        "sigma2": sigma2_used if sigma2_used > 0.0 else None,
        "sigma2_fallback": sigma2_fallback,
        "sigma2_measured": float(sigma2) if sigma2 else None,
        "damping_initial": damp_initial,
        "damping_min": rho / (1.0 - rho) * sigma2_used if sigma2_used > 0.0 else 1e-12,
        "damping_max": 100.0 * max(damp_initial, 1e-12),
        "damping_growth": 4.0,
        "stages": stages,
        "stage_power": 1.5,
        "max_stage_iter": 12,
        "prune_ratio": 0.02,
        "auto_prune": 0.05,
        "ghost_margin_mm": 3.0 * float(max_cell_eq_diameter)
        if max_cell_eq_diameter
        else None,
    }


def measure_pack(
    *,
    points: np.ndarray,
    targets: np.ndarray,
    domain_spec: Mapping[str, object],
    obstacles=None,
    diameters: np.ndarray | None = None,
    rho: float = 0.1,
    box: float = 20.0,
    lanczos: bool = True,
) -> dict:
    from laguerre_core.alexandrov._jacobian import _build_weight_jacobian
    from laguerre_core.free_domain import ObstacleSet
    from laguerre_core.free_domain._alexandrov_bridge import (
        FreeCells,
        free_cells_from_arrays,
        free_domain_spec,
    )
    from laguerre_core.free_domain._clip import (
        box_domain_limits,
        clip_cells,
        free_domain_target_scale,
    )
    from laguerre_core.tessellation.tessellation_backend import (
        _load_geogram_compute_cells_arrays,
    )

    pts = np.ascontiguousarray(points, dtype=float)
    n = len(pts)
    if n < 4:
        raise ValueError(
            f"measure_pack needs >= 4 points for a 3D power diagram, got {n}"
        )
    dom = (
        free_domain_spec(domain_spec, obstacles)
        if obstacles is not None
        else dict(domain_spec)
    )
    tgt = np.asarray(targets, dtype=float)
    if obstacles is not None:
        tgt = tgt * free_domain_target_scale(
            tgt, None, obstacles, box**3, box_domain_limits(dom)
        )
    else:
        tgt = tgt * (float(dom.get("volume", tgt.sum())) / tgt.sum())
    t = time.perf_counter()
    arr = _load_geogram_compute_cells_arrays()(
        pts, np.zeros(n), {k: v for k, v in dom.items() if k != "volume"}
    )
    t_eval = time.perf_counter() - t
    free = FreeCells.from_backend(arr)
    clip = clip_cells(free, obstacles) if obstacles is not None else None
    base = np.zeros(n)
    base[free.cell_ids] = clip.free_volume if clip is not None else free.volume
    d_eq = (6.0 * np.asarray(arr["volumes"], dtype=float) / np.pi) ** (1.0 / 3.0)
    span = 1.0
    if diameters is not None and len(diameters):
        d = np.asarray(diameters, dtype=float)
        span = float(d.max() / d.min())
    sigma2 = None
    t_lan = 0.0
    if lanczos and clip is not None:
        cells = free_cells_from_arrays(arr, clip)
        jac = _build_weight_jacobian(
            cells=cells, points=pts, count=n, min_internal_face_area=1e-09
        )
        t = time.perf_counter()
        sigma2 = sigma2_from_jacobian(jac)
        t_lan = time.perf_counter() - t
    rec = recommend_solver_params(
        targets=tgt,
        base_volumes=base,
        span=span,
        sigma2=sigma2,
        rho=rho,
        domain_edge=box,
        max_cell_eq_diameter=float(d_eq.max()),
    )
    rec["n_cells"] = int(n)
    rec["domain_edge_mm"] = float(box)
    rec["L_over_H"] = rec["L_typ_radius_mm"] / float(box)
    rec["max_cell_eq_diameter_mm"] = float(d_eq.max())
    rec["target_span_volume"] = float(tgt.max() / tgt.min())
    rec["timing_s"] = {"eval": t_eval, "lanczos": t_lan}
    return rec
