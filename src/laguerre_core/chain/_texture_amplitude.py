from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._texture_room import calibrate_alpha, default_curve

__all__ = [
    "DEPTH_BIN_EDGES_MM",
    "DEPTH_POLICIES",
    "RELATIVE_BINNINGS",
    "binned_population_mtd_target",
    "population_mtd_target",
    "resolve_mtd_texture_amplitude",
]
DEPTH_POLICIES = ("fixed", "population", "per_particle")
DEPTH_BIN_EDGES_MM = (0.15, 0.3, 0.6, 1.18, 2.36)
RELATIVE_BINNINGS = ("global", "size_bin")


def population_mtd_target(
    mtd_over_r_target: np.ndarray, quantile: float = 0.5
) -> np.ndarray:
    t = np.asarray(mtd_over_r_target, float)
    qv = float(np.quantile(t, float(np.clip(quantile, 0.0, 1.0)))) if t.size else 0.0
    return np.full(t.shape, qv, float)


def binned_population_mtd_target(
    mtd_over_r_target: np.ndarray,
    diameter: np.ndarray,
    bins: tuple[float, ...] = DEPTH_BIN_EDGES_MM,
    quantile: float = 0.5,
    *,
    fallback_global: bool = True,
) -> np.ndarray:
    t = np.asarray(mtd_over_r_target, float)
    d = np.asarray(diameter, float)
    if t.shape != d.shape:
        raise ValueError(
            f"binned_population_mtd_target: mtd and diameter shapes differ {t.shape} vs {d.shape}"
        )
    q = float(np.clip(quantile, 0.0, 1.0))
    finite = np.isfinite(t)
    global_q = float(np.quantile(t[finite], q)) if finite.any() else 0.0
    out = np.full(t.shape, global_q if fallback_global else np.nan, float)
    edges = np.asarray(bins, float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError(
            f"binned_population_mtd_target: bins needs >= 2 ascending edges, got {bins!r}"
        )
    if np.any(np.diff(edges) <= 0.0):
        raise ValueError(
            f"binned_population_mtd_target: bins must be strictly ascending, got {bins!r}"
        )
    idx = np.searchsorted(edges, d, side="right") - 1
    idx = np.where(d == edges[-1], len(edges) - 2, idx)
    for b in range(len(edges) - 1):
        in_bin = (idx == b) & np.isfinite(d)
        if not in_bin.any():
            continue
        vals = t[in_bin & finite]
        if vals.size:
            out[in_bin] = float(np.quantile(vals, q))
    return out


def resolve_mtd_texture_amplitude(
    mtd_over_r_target: np.ndarray,
    sphericity_target: np.ndarray,
    *,
    alpha: float,
    subdiv: int,
    l_max: int,
    q: float,
    seed: int,
    log=print,
    depth_policy: str = "population",
    relative_quantile: float = 0.5,
) -> tuple[np.ndarray, float, dict]:
    policy = str(depth_policy).strip().lower()
    if policy not in DEPTH_POLICIES:
        raise ValueError(
            f"depth_policy must be one of {DEPTH_POLICIES}, got {depth_policy!r}"
        )
    _mtd_tgt = np.asarray(mtd_over_r_target, float)
    if policy == "population":
        _mtd_tgt = population_mtd_target(_mtd_tgt, relative_quantile)
    _psi_tgt = np.asarray(sphericity_target, float)
    _alpha_guess = float(alpha)
    _cv = default_curve(
        subdiv=int(subdiv), l_min=2, l_max=int(l_max), alpha=_alpha_guess, q=float(q)
    )
    a_mtd = _cv.a_from_mtd_over_r(_mtd_tgt)
    alpha_report = calibrate_alpha(
        a_mtd,
        _psi_tgt,
        subdiv=int(subdiv),
        l_min=2,
        l_max=int(l_max),
        q=float(q),
        seed=int(seed),
    )
    _n_fp = 0
    for _fp in range(2):
        if not alpha_report["converged"]:
            break
        _a_new = float(alpha_report["alpha"])
        if abs(_a_new - _alpha_guess) <= 0.0001 * max(1.0, abs(_alpha_guess)):
            _alpha_guess = _a_new
            break
        _alpha_guess = _a_new
        _cv = default_curve(
            subdiv=int(subdiv),
            l_min=2,
            l_max=int(l_max),
            alpha=_alpha_guess,
            q=float(q),
        )
        a_mtd = _cv.a_from_mtd_over_r(_mtd_tgt)
        alpha_report = calibrate_alpha(
            a_mtd,
            _psi_tgt,
            subdiv=int(subdiv),
            l_min=2,
            l_max=int(l_max),
            q=float(q),
            seed=int(seed),
        )
        _n_fp += 1
    if alpha_report["converged"]:
        _a_fin = float(alpha_report["alpha"])
        if abs(_a_fin - _alpha_guess) > 1e-12:
            _alpha_guess = _a_fin
            _cv = default_curve(
                subdiv=int(subdiv),
                l_min=2,
                l_max=int(l_max),
                alpha=_alpha_guess,
                q=float(q),
            )
        a_mtd = _cv.a_from_mtd_over_r(_mtd_tgt)
    cv0 = _cv
    log(
        f"texture alpha/depth fixed point: {_n_fp + 1} rounds, alpha {float(alpha):.4f} -> {_alpha_guess:.4f} (one alpha for inversion and carving)"
    )
    if alpha_report["converged"]:
        alpha_carve = float(alpha_report["alpha"])
        log(
            f"texture depth <- measured Surface_MTD: a p50 {np.median(a_mtd):.4f} (MTD/r p50 {np.median(_mtd_tgt):.4f}); groove spectrum slope alpha calibrated from psi = {alpha_carve:.4f} (predicted psi p10/p50/p90 {alpha_report['psi_predicted_p10']:.3f}/{alpha_report['psi_predicted_p50']:.3f}/{alpha_report['psi_predicted_p90']:.3f}, table psi {alpha_report['psi_table_p10']:.3f}/{alpha_report['psi_table_p50']:.3f}/{alpha_report['psi_table_p90']:.3f})"
        )
    else:
        _want = float(alpha_report["wanted"])
        _a_psi = float(np.median(cv0.a_from_psi(np.full(1, _want))))
        _mtd_model = float(np.median(cv0.mtd_over_r_of_a(np.full(1, _a_psi))))
        _mtd_table = float(np.median(_mtd_tgt))
        alpha_carve = float(_alpha_guess)
        log(
            f"WARNING alpha at the fixed depth a p50 {np.median(a_mtd):.4f} (measured-MTD anchor) can only move psi to [{alpha_report['range'][0]:.3f}, {alpha_report['range'][1]:.3f}], short of the table psi {_want:.3f} -- alpha is not a psi knob at this depth. The psi range reachable through depth is [{float(cv0.psi_of_a(cv0.a[-1:])[0]):.3f}, {float(cv0.psi_of_a(np.zeros(1))[0]):.3f}] (a in [0, {cv0.a[-1]:.2f}]), and the table psi lies inside it: a = {_a_psi:.4f}, but that depth gives model MTD/r {_mtd_model:.4f} vs table {_mtd_table:.4f} ({_mtd_model / max(_mtd_table, 1e-30):.2f}x) => the model MTD and the table Surface_MTD use different definitions and must be settled separately. Keep the Surface_MTD depth anchor for now, report psi as a reachability diagnostic at the same spectral slope, and never silently switch to a psi-only depth."
        )
    return (np.asarray(a_mtd, float), float(alpha_carve), alpha_report)
