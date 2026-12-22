from __future__ import annotations
from collections.abc import Iterable
from typing import Any
import numpy as np
from scipy import stats as _sp_stats


def format_summary_metric(
    value: float | None, precision: int = 0, default: float = 0.0
) -> str:
    number = float(value) if value is not None and np.isfinite(value) else default
    return f"{number:.{precision}f}"


def _add_distribution_moments(
    summary: dict[str, Any], prefix: str, arr: list[float]
) -> None:
    if not arr:
        return
    a = np.asarray(arr, dtype=float)
    if a.size >= 3:
        summary[f"{prefix}_skewness"] = round(float(_sp_stats.skew(a)), 3)
    if a.size >= 4:
        summary[f"{prefix}_kurtosis"] = round(
            float(_sp_stats.kurtosis(a, fisher=True)), 3
        )
    sigma = float(np.std(a, ddof=1)) if a.size >= 2 else 0.0
    summary[f"{prefix}_std_pct"] = round(sigma, 1)
    mu = float(np.mean(a))
    if sigma > 1e-09:
        for k in (2, 3):
            tail_actual = float(np.mean(np.abs(a - mu) >= k * sigma)) * 100.0
            bound = 100.0 / (k * k)
            summary[f"{prefix}_empirical_tail_k{k}_pct"] = round(tail_actual, 2)
            summary[f"{prefix}_chebyshev_k{k}_upper_bound_pct"] = round(bound, 2)


def _finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _first_finite(row: dict[str, Any], keys: Iterable[str]) -> float | None:
    for key in keys:
        if key not in row:
            continue
        value = _finite_float(row[key])
        if value is not None:
            return value
    return None


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def build_summary(per_particle, size_bins=None):

    def finite_values(*keys: str) -> list[float]:
        vals = []
        for row in per_particle:
            val = _first_finite(row, keys)
            if val is not None:
                vals.append(val)
        return vals

    errors_vol = finite_values(
        "solver_cell_volume_rel_error_pct", "volume_rel_error_pct"
    )
    errors_sph = finite_values("sphericity_error_pct")
    errors_elo = finite_values("elongation_error_pct")
    errors_fla = finite_values("flatness_error_pct")
    wall_ratios = finite_values("internal_wall_area_ratio")
    missing_cells = sum(
        (not _as_bool(row.get("cell_present", False)) for row in per_particle)
    )
    invalid_morphology = sum(
        (not _as_bool(row.get("morphology_valid", False)) for row in per_particle)
    )
    near_boundary = [
        row
        for row in per_particle
        if _as_bool(row.get("near_internal_boundary", False))
    ]
    near_flat = [
        float(r["flatness_error_pct"])
        for r in near_boundary
        if "flatness_error_pct" in r and np.isfinite(float(r["flatness_error_pct"]))
    ]
    near_elong = [
        float(r["elongation_error_pct"])
        for r in near_boundary
        if "elongation_error_pct" in r and np.isfinite(float(r["elongation_error_pct"]))
    ]
    near_wall = [
        float(r["internal_wall_area_ratio"])
        for r in near_boundary
        if "internal_wall_area_ratio" in r
        and np.isfinite(float(r["internal_wall_area_ratio"]))
    ]
    summary = {
        "n_particles": len(per_particle),
        "missing_cell_count": int(missing_cells),
        "invalid_morphology_count": int(invalid_morphology),
        "solver_cell_volume_rms_pct": float(
            np.sqrt(np.mean([e**2 for e in errors_vol]))
        )
        if errors_vol
        else None,
        "solver_cell_volume_p95_pct": float(np.percentile(errors_vol, 95))
        if errors_vol
        else None,
        "sphericity_mean_pct": float(np.mean(errors_sph)) if errors_sph else None,
        "sphericity_p95_pct": float(np.percentile(errors_sph, 95))
        if errors_sph
        else None,
        "elongation_mean_pct": float(np.mean(errors_elo)) if errors_elo else None,
        "elongation_p95_pct": float(np.percentile(errors_elo, 95))
        if errors_elo
        else None,
        "flatness_mean_pct": float(np.mean(errors_fla)) if errors_fla else None,
        "flatness_p95_pct": float(np.percentile(errors_fla, 95))
        if errors_fla
        else None,
        "internal_boundary_particle_count": int(len(near_boundary)),
        "internal_boundary_flatness_p95_pct": float(np.percentile(near_flat, 95))
        if near_flat
        else None,
        "internal_boundary_elongation_p95_pct": float(np.percentile(near_elong, 95))
        if near_elong
        else None,
        "internal_wall_area_ratio_mean": float(np.mean(wall_ratios))
        if wall_ratios
        else None,
        "internal_wall_area_ratio_p95": float(np.percentile(wall_ratios, 95))
        if wall_ratios
        else None,
        "internal_boundary_wall_area_ratio_mean": float(np.mean(near_wall))
        if near_wall
        else None,
        "internal_boundary_wall_area_ratio_p95": float(np.percentile(near_wall, 95))
        if near_wall
        else None,
    }
    summary["volume_rms_pct"] = summary["solver_cell_volume_rms_pct"]
    summary["volume_p95_pct"] = summary["solver_cell_volume_p95_pct"]
    for label, arr in [
        ("volume", errors_vol),
        ("sphericity", errors_sph),
        ("elongation", errors_elo),
        ("flatness", errors_fla),
    ]:
        _add_distribution_moments(summary, f"{label}_error", arr)
    face_area_flatness_pairs = [
        (area, flatness)
        for row in per_particle
        if (area := _first_finite(row, ("total_face_area",))) is not None
        and (flatness := _first_finite(row, ("flatness_error_pct",))) is not None
    ]
    if len(face_area_flatness_pairs) >= 4:
        fa_q = np.asarray([pair[0] for pair in face_area_flatness_pairs], dtype=float)
        fl_q = np.asarray([pair[1] for pair in face_area_flatness_pairs], dtype=float)
        if len(fa_q) >= 4:
            quartiles = np.percentile(fa_q, [25, 50, 75])
            summary["face_area_quartiles_mm2"] = [round(float(q), 1) for q in quartiles]
            for q_lo, q_hi, q_label in [
                (0, quartiles[0], "Q1_low_area"),
                (quartiles[0], quartiles[1], "Q2"),
                (quartiles[1], quartiles[2], "Q3"),
                (quartiles[2], np.inf, "Q4_high_area"),
            ]:
                q_mask = (fa_q >= q_lo) & (fa_q < q_hi)
                if q_mask.sum() > 0:
                    q_flat = fl_q[q_mask]
                    key = q_label.lower()
                    summary[f"face_area_{key}_n"] = int(q_mask.sum())
                    summary[f"face_area_{key}_flatness_mean_pct"] = round(
                        float(np.mean(q_flat)), 1
                    )
    if size_bins is None:
        size_bins = [3.0, 5.0, 7.0, 10.0, 14.0, 20.0]
    for i in range(len(size_bins) - 1):
        lo, hi = (float(size_bins[i]), float(size_bins[i + 1]))
        mask = [
            (diameter := _first_finite(row, ("target_diameter",))) is not None
            and lo <= diameter < hi
            for row in per_particle
        ]
        if not any(mask):
            continue
        g_flat = [
            value
            for row, selected in zip(per_particle, mask, strict=True)
            if selected
            and (value := _first_finite(row, ("flatness_error_pct",))) is not None
        ]
        g_elong = [
            value
            for row, selected in zip(per_particle, mask, strict=True)
            if selected
            and (value := _first_finite(row, ("elongation_error_pct",))) is not None
        ]
        g_sph = [
            value
            for row, selected in zip(per_particle, mask, strict=True)
            if selected
            and (value := _first_finite(row, ("sphericity_error_pct",))) is not None
        ]
        lo_str = f"{lo:g}".replace(".", "p")
        hi_str = f"{hi:g}".replace(".", "p")
        summary[f"group_{lo_str}_{hi_str}_n"] = int(sum(mask))
        summary[f"group_{lo_str}_{hi_str}_sph_p95"] = (
            float(np.percentile(g_sph, 95)) if g_sph else None
        )
        summary[f"group_{lo_str}_{hi_str}_sph_p50"] = (
            float(np.percentile(g_sph, 50)) if g_sph else None
        )
        summary[f"group_{lo_str}_{hi_str}_sph_pct_under_10pct"] = (
            float(np.mean(np.array(g_sph) < 10.0) * 100.0) if g_sph else None
        )
        summary[f"group_{lo_str}_{hi_str}_flat_p95"] = (
            float(np.percentile(g_flat, 95)) if g_flat else None
        )
        summary[f"group_{lo_str}_{hi_str}_elong_p95"] = (
            float(np.percentile(g_elong, 95)) if g_elong else None
        )
        _add_distribution_moments(summary, f"group_{lo_str}_{hi_str}_flat", g_flat)
    return summary


def compute_pdf_error(per_particle, sampling_data=None, n_bins=20):
    del sampling_data
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    target_volumes: list[float] = []
    actual_volumes: list[float] = []
    for row in per_particle:
        target = _first_finite(row, ("solver_cell_target_volume", "target_volume"))
        actual = _first_finite(row, ("solver_cell_actual_volume", "actual_volume"))
        if (
            target is not None
            and actual is not None
            and (target > 0.0)
            and (actual > 0.0)
        ):
            target_volumes.append(target)
            actual_volumes.append(actual)
    target_v = np.asarray(target_volumes, dtype=float)
    actual_v = np.asarray(actual_volumes, dtype=float)
    n_valid = len(target_v)
    result: dict[str, Any] = {
        "basis": "solver_cell_equivalent_diameter",
        "diameter_definition": "(6V/pi)^(1/3)",
        "weighting": "volume",
        "n_bins": n_bins,
        "n_valid_pairs": n_valid,
        "n_excluded_particles": int(len(per_particle) - n_valid),
        "n_target_particles": n_valid,
        "n_actual_particles": n_valid,
    }
    if n_valid == 0:
        return result | {
            "pdf_l1_distance": float("nan"),
            "pdf_ks_distance": float("nan"),
            "target_volume_total": 0.0,
            "actual_volume_total": 0.0,
        }
    target_d = np.cbrt(6.0 * target_v / np.pi)
    actual_d = np.cbrt(6.0 * actual_v / np.pi)
    d_min = float(min(np.min(target_d), np.min(actual_d)))
    d_max = float(max(np.max(target_d), np.max(actual_d)))
    lower = max(d_min * 0.95, 1e-12)
    upper = d_max * 1.05
    bins = np.logspace(np.log10(lower), np.log10(upper), n_bins + 1)
    target_hist, _ = np.histogram(target_d, bins=bins, weights=target_v)
    actual_hist, _ = np.histogram(actual_d, bins=bins, weights=actual_v)
    target_mass = target_hist / np.sum(target_hist)
    actual_mass = actual_hist / np.sum(actual_hist)
    l1 = float(np.sum(np.abs(target_mass - actual_mass)))
    support = np.sort(np.concatenate([target_d, actual_d]))
    target_order = np.argsort(target_d)
    actual_order = np.argsort(actual_d)
    target_cdf = np.cumsum(target_v[target_order]) / np.sum(target_v)
    actual_cdf = np.cumsum(actual_v[actual_order]) / np.sum(actual_v)
    cdf_target = np.concatenate([[0.0], target_cdf])[
        np.searchsorted(target_d[target_order], support, side="right")
    ]
    cdf_actual = np.concatenate([[0.0], actual_cdf])[
        np.searchsorted(actual_d[actual_order], support, side="right")
    ]
    ks = float(np.max(np.abs(cdf_target - cdf_actual)))
    return result | {
        "pdf_l1_distance": l1,
        "pdf_ks_distance": ks,
        "target_volume_total": float(np.sum(target_v)),
        "actual_volume_total": float(np.sum(actual_v)),
    }


def compute_morphology_distribution_error(
    per_particle: list[dict],
    size_bins: list[float] | None = None,
    min_samples_per_bin: int = 5,
) -> dict:
    if size_bins is None:
        size_bins = [3.0, 5.0, 7.0, 10.0, 14.0, 20.0]
    from scipy.stats import wasserstein_distance

    metrics = ["sphericity", "elongation", "flatness"]
    actual: dict[str, list[float]] = {k: [] for k in metrics}
    target: dict[str, list[float]] = {k: [] for k in metrics}
    diameters_all: dict[str, list[float]] = {k: [] for k in metrics}
    for row in per_particle:
        dia = float(row.get("target_diameter", 0))
        if dia <= 0:
            continue
        for k in metrics:
            a = row.get(f"actual_{k}", float("nan"))
            t_val = row.get(f"target_{k}", float("nan"))
            if np.isfinite(a) and np.isfinite(t_val):
                actual[k].append(float(a))
                target[k].append(float(t_val))
                diameters_all[k].append(dia)

    def _scale_for(values: np.ndarray) -> float:
        std = float(np.std(values))
        mean = float(np.mean(values))
        return max(std, 0.05 * max(mean, 1e-09))

    per_metric: dict[str, dict[str, float]] = {}
    for k in metrics:
        a = np.array(actual[k], dtype=float)
        t = np.array(target[k], dtype=float)
        if len(a) == 0:
            per_metric[k] = {"emd": float("nan"), "ks": float("nan"), "n_valid": 0}
            continue
        scale = _scale_for(t)
        emd = float(wasserstein_distance(a / scale, t / scale))
        combined = np.sort(np.concatenate([a, t]))
        cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
        cdf_t = np.searchsorted(np.sort(t), combined, side="right") / len(t)
        ks = float(np.max(np.abs(cdf_a - cdf_t)))
        per_metric[k] = {"emd": round(emd, 6), "ks": round(ks, 6), "n_valid": len(a)}
    per_metric_per_bin: dict[str, list[dict]] = {k: [] for k in metrics}
    for i in range(len(size_bins) - 1):
        lo, hi = (size_bins[i], size_bins[i + 1])
        for k in metrics:
            dia_arr = np.array(diameters_all[k], dtype=float)
            mask = (dia_arr >= lo) & (dia_arr < hi)
            n_bin = int(np.sum(mask))
            if n_bin < min_samples_per_bin:
                continue
            a = np.array(actual[k], dtype=float)[mask]
            t = np.array(target[k], dtype=float)[mask]
            scale = _scale_for(t)
            emd = float(wasserstein_distance(a / scale, t / scale))
            combined = np.sort(np.concatenate([a, t]))
            cdf_a = np.searchsorted(np.sort(a), combined, side="right") / len(a)
            cdf_t = np.searchsorted(np.sort(t), combined, side="right") / len(t)
            ks = float(np.max(np.abs(cdf_a - cdf_t)))
            per_metric_per_bin[k].append(
                {
                    "bin_lo": lo,
                    "bin_hi": hi,
                    "n": n_bin,
                    "emd": round(emd, 6),
                    "ks": round(ks, 6),
                }
            )
    return {
        "scope": "solver_cell_morphology_proxy",
        "actual_geometry": "post_solve_laguerre_cell",
        "target_geometry": "stage2_aggregate_morphology_target",
        "acceptance_scope": "not_final_bare_aggregate_surface",
        "per_metric": per_metric,
        "per_metric_per_bin": per_metric_per_bin,
    }
