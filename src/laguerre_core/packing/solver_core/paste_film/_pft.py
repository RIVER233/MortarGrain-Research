from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np


def derive_coating_params_from_wc(
    water_cement_ratio: float,
    *,
    t_0_ref_um: float = 20.0,
    t_0_slope_um: float = 20.0,
    cf_intercept: float = 0.6,
    cf_slope: float = 0.4,
    cf_min: float = 0.55,
    cf_max: float = 0.9,
) -> tuple[float, float]:
    wc = float(water_cement_ratio)
    if wc < 0:
        raise ValueError(f"water_cement_ratio must be ≥ 0, got {wc}")
    t_0 = t_0_ref_um + t_0_slope_um * wc
    cf = cf_intercept + cf_slope * wc
    cf = max(cf_min, min(cf_max, cf))
    return (t_0, cf)


def _surface_area_coating_volume(
    diameters_mm: np.ndarray,
    sphericity: np.ndarray,
    bare_volumes: np.ndarray,
    thickness_mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    d = np.asarray(diameters_mm, dtype=float)
    psi = np.asarray(sphericity, dtype=float)
    bv = np.asarray(bare_volumes, dtype=float)
    t = np.asarray(thickness_mm, dtype=float)
    if not d.ndim == psi.ndim == bv.ndim == t.ndim == 1:
        raise ValueError("film inputs must be one-dimensional arrays")
    if not len(d) == len(psi) == len(bv) == len(t):
        raise ValueError("film input arrays must have equal length")
    if not (
        np.isfinite(d).all()
        and np.isfinite(psi).all()
        and np.isfinite(bv).all()
        and np.isfinite(t).all()
    ):
        raise ValueError("film inputs must be finite")
    if np.any(d <= 0.0) or np.any(bv <= 0.0) or np.any(t < 0.0):
        raise ValueError(
            "diameters and bare volumes must be positive; thickness must be non-negative"
        )
    psi = np.clip(psi, 0.3, 1.0)
    area = np.pi * d**2 / psi
    coating = area * t
    effective = bv + coating
    margin = coating / bv
    return (effective, margin, float(coating.sum()))


@dataclass(frozen=True)
class PFTResult:
    PFT_mm: float
    coating_volume: float
    margins: np.ndarray
    effective_volumes: np.ndarray
    bare_volumes: np.ndarray
    virtual_budget: float
    domain_volume: float
    packing_density: float


def compute_pft(
    diameters_mm: np.ndarray,
    *,
    domain_volume_mm3: float,
    packing_density: float = 0.65,
    phi_max: float = 0.75,
    bare_volumes: np.ndarray | None = None,
    sphericity: np.ndarray | None = None,
) -> PFTResult:
    d = np.asarray(diameters_mm, dtype=float)
    domain_v = float(domain_volume_mm3)
    phi = float(packing_density)
    v_paste = domain_v * (1.0 - phi)
    if sphericity is not None:
        psi = np.clip(np.asarray(sphericity, dtype=float), 0.3, 1.0)
        s_agg = float(np.sum(np.pi * d**2 / psi))
    else:
        s_agg = float(np.sum(np.pi * d**2))
    if bare_volumes is not None:
        _v_agg = float(np.sum(np.asarray(bare_volumes, dtype=float)))
    else:
        _v_agg = np.pi / 6.0 * np.sum(d**3)
    phi_max_eff = float(phi_max)
    v_filling = _v_agg * (1.0 - phi_max_eff) / max(phi_max_eff, 1e-09)
    v_excess = max(v_paste - v_filling, 0.0)
    pft = v_excess / s_agg if s_agg > 0 else 0.0
    if bare_volumes is None:
        bv = np.pi / 6.0 * d**3
    else:
        bv = np.asarray(bare_volumes, dtype=float)
    if sphericity is None:
        psi = np.ones_like(d, dtype=float)
    coating = _surface_area_coating_volume(d, psi, bv, np.full_like(d, pft))
    ev, margin, coating_volume = coating
    virtual_budget = domain_v - float(np.sum(ev))
    if virtual_budget < 0:
        raise ValueError(
            f"surface-area coating targets exceed the domain volume: sum(V_cell)={float(ev.sum()):.9g} > V_domain={domain_v:.9g}"
        )
    return PFTResult(
        PFT_mm=float(pft),
        coating_volume=float(coating_volume),
        margins=margin,
        effective_volumes=ev,
        bare_volumes=bv.copy(),
        virtual_budget=float(virtual_budget),
        domain_volume=domain_v,
        packing_density=phi,
    )


def inflate_volumes(
    diameters_mm: np.ndarray,
    pft_mm: float,
    *,
    bare_volumes: np.ndarray | None = None,
    sphericity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(diameters_mm, dtype=float)
    if bare_volumes is None:
        bv = np.pi / 6.0 * d**3
    else:
        bv = np.asarray(bare_volumes, dtype=float)
    psi = (
        np.ones_like(d, dtype=float)
        if sphericity is None
        else np.asarray(sphericity, dtype=float)
    )
    ev, margin, _ = _surface_area_coating_volume(
        d, psi, bv, np.full_like(d, float(pft_mm))
    )
    return (ev, margin)


@dataclass(frozen=True)
class CoatingResult:
    coating_mm: np.ndarray
    t_0_mm: float
    alpha: float
    coating_volume: float
    margins: np.ndarray
    effective_volumes: np.ndarray
    bare_volumes: np.ndarray
    virtual_budget: float
    domain_volume: float
    packing_density: float
    pft_fine_um: float = 0.0
    mft_coarse_um: float = 0.0


def compute_coating_multiscale(
    diameters_mm: np.ndarray,
    *,
    domain_volume_mm3: float,
    packing_density: float = 0.65,
    t_0_um: float = 20.0,
    coating_fraction: float = 0.85,
    bare_volumes: np.ndarray | None = None,
    sphericity: np.ndarray | None = None,
) -> CoatingResult:
    d = np.asarray(diameters_mm, dtype=float)
    domain_v = float(domain_volume_mm3)
    phi = float(packing_density)
    t_0 = float(t_0_um) / 1000.0
    if sphericity is not None:
        psi = np.clip(np.asarray(sphericity, dtype=float), 0.3, 1.0)
    else:
        psi = np.ones_like(d, dtype=float)
    s_i = np.pi * d**2 / psi
    s_agg = float(np.sum(s_i))
    if bare_volumes is not None:
        bv = np.asarray(bare_volumes, dtype=float)
    else:
        bv = np.pi / 6.0 * d**3
    v_paste = domain_v * (1.0 - phi)
    v_coating_target = float(coating_fraction) * v_paste
    v_min_coating = t_0 * s_agg
    if v_min_coating > v_coating_target:
        t_0 = v_coating_target / s_agg if s_agg > 0 else 0.0
        alpha = 0.0
    else:
        sd_sum = float(np.sum(s_i * d))
        alpha = (v_coating_target - t_0 * s_agg) / sd_sum if sd_sum > 0 else 0.0
        alpha = max(alpha, 0.0)
    t_i = t_0 + alpha * d
    ev, margin, v_coating_actual = _surface_area_coating_volume(d, psi, bv, t_i)
    virtual_budget = domain_v - float(np.sum(ev))
    if virtual_budget < 0:
        raise ValueError(
            f"surface-area coating targets exceed the domain volume: sum(V_cell)={float(ev.sum()):.9g} > V_domain={domain_v:.9g}"
        )
    fine_mask = d < 1.2
    coarse_mask = d > 5.0
    pft_fine = float(np.mean(t_i[fine_mask])) * 1000 if np.any(fine_mask) else 0.0
    mft_coarse = float(np.mean(t_i[coarse_mask])) * 1000 if np.any(coarse_mask) else 0.0
    return CoatingResult(
        coating_mm=t_i,
        t_0_mm=float(t_0),
        alpha=float(alpha),
        coating_volume=float(v_coating_actual),
        margins=margin,
        effective_volumes=ev,
        bare_volumes=bv.copy(),
        virtual_budget=float(virtual_budget),
        domain_volume=domain_v,
        packing_density=phi,
        pft_fine_um=pft_fine,
        mft_coarse_um=mft_coarse,
    )


_SEGMENTED_DEFAULTS: dict[str, dict[str, float]] = {
    "mortar_pft": {
        "phi_star": 0.743,
        "t_max_bound_um": 120.0,
        "d_start_fallback_mm": 0.3,
        "desc": "Mortar (0.075-4.75mm): K&L PFT, class average capped at 120μm (K&L 2012 mortar window)",
    },
    "full_multiscale": {
        "phi_star": 0.78,
        "t_max_bound_um": 60.0,
        "d_start_fallback_mm": 0.5,
        "desc": "Full gradation (0.15-19mm): de Larrard t∝d + ITZ floor, no MFT",
    },
    "kl_mft": {
        "phi_star": 0.885,
        "t_max_bound_um": 900.0,
        "d_start_fallback_mm": 1.18,
        "desc": "K&L compatible (1.18-31.5mm): K&L MFT, class average capped at 0.9mm",
    },
}
_T_MIN_KWAN: dict[str, float] = {
    "mortar_pft": 20.0,
    "full_multiscale": 20.0,
    "kl_mft": 20.0,
}


def resolve_t_min_um(
    mode: str = "mortar_pft", override_um: float | None = None
) -> tuple[float, str]:
    if override_um is not None:
        val = float(override_um)
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(
                f"paste_film.t_min_um must be a positive finite number of um, got {override_um!r}"
            )
        return (val, "config: paste_film.t_min_um")
    return (_T_MIN_KWAN[mode], f"default: K&L minimum film for {mode}")


def _excess_paste_volume(v_paste: float, v_agg: float, phi_max: float) -> float:
    if phi_max <= 0.0:
        return v_paste
    v_filling = v_agg * (1.0 - phi_max) / phi_max
    return max(v_paste - v_filling, 0.0)


def compute_coating_segmented(
    diameters_mm: np.ndarray,
    *,
    mode: str = "full_multiscale",
    domain_volume_mm3: float = 1000000.0,
    packing_density: float = 0.65,
    water_cement_ratio: float = 0.4,
    phi_star: float | None = None,
    t_max_bound_um: float | None = None,
    d_start_fallback_mm: float | None = None,
    bare_volumes: np.ndarray | None = None,
    sphericity: np.ndarray | None = None,
    t_min_um: float | None = None,
    full_packing_density: float | None = None,
    full_agg_volume_mm3: float | None = None,
) -> CoatingResult:
    if mode not in _SEGMENTED_DEFAULTS:
        raise ValueError(
            f"Unknown mode {mode!r}.  Choose from: {list(_SEGMENTED_DEFAULTS)}"
        )
    cfg = _SEGMENTED_DEFAULTS[mode]
    d = np.asarray(diameters_mm, dtype=float)
    domain_v = float(domain_volume_mm3)
    phi = float(packing_density)
    phi_star_val = float(phi_star if phi_star is not None else cfg["phi_star"])
    t_max_bound_mm = float(
        (t_max_bound_um if t_max_bound_um is not None else cfg["t_max_bound_um"])
        / 1000.0
    )
    d_start_fb = float(
        d_start_fallback_mm
        if d_start_fallback_mm is not None
        else cfg["d_start_fallback_mm"]
    )
    t_min_mm = resolve_t_min_um(mode, t_min_um)[0] / 1000.0
    if sphericity is not None:
        psi = np.clip(np.asarray(sphericity, dtype=float), 0.3, 1.0)
    else:
        psi = np.ones_like(d, dtype=float)
    s_i = np.pi * d**2 / psi
    s_agg = float(np.sum(s_i))
    if bare_volumes is not None:
        bv = np.asarray(bare_volumes, dtype=float)
    else:
        bv = np.pi / 6.0 * d**3
    v_agg_modeled = float(np.sum(bv))
    if mode == "kl_mft":
        if full_agg_volume_mm3 is not None:
            _ = float(full_agg_volume_mm3)
        elif full_packing_density is not None:
            _ = float(full_packing_density) * domain_v
        v_mortar = domain_v - v_agg_modeled
        coarse_mask = d > 5.0
        if np.any(coarse_mask):
            s_coarse = float(np.sum(s_i[coarse_mask]))
            v_coarse = float(np.sum(bv[coarse_mask]))
        else:
            s_coarse = s_agg
            v_coarse = v_agg_modeled
        v_filling_c = v_coarse * (1.0 - phi_star_val) / phi_star_val
        v_excess_mortar = max(v_mortar - v_filling_c, 0.0)
        mft_mm = v_excess_mortar / s_coarse if s_coarse > 0 else 0.0
        t_mft = float(np.clip(mft_mm, t_min_mm, t_max_bound_mm))
        d_transition = 5.0
        ramp_mask = (d > np.min(d)) & (d < d_transition)
        cap_mask = d >= d_transition
        floor_mask = ~ramp_mask & ~cap_mask
        t_i = np.empty_like(d)
        t_i[floor_mask] = t_min_mm
        if np.any(ramp_mask):
            d_ramp = d[ramp_mask]
            d_ramp_min = float(np.min(d[ramp_mask]))
            frac = (d_ramp - d_ramp_min) / (d_transition - d_ramp_min)
            t_i[ramp_mask] = t_min_mm + frac * (t_mft - t_min_mm)
        t_i[cap_mask] = t_mft
        alpha = 0.0
        t_max_mm = float(t_mft)
        d_start = float(np.min(d))
        d_end_mm = d_transition
    else:
        if phi_star_val <= phi:
            alpha = 0.0
        else:
            alpha = (phi_star_val / phi) ** (1.0 / 3.0) - 1.0
        alpha = max(alpha, 0.0)
        v_paste = domain_v * (1.0 - phi)
        v_excess = _excess_paste_volume(v_paste, v_agg_modeled, phi_star_val)
        if alpha > 0.0:
            d_start_auto = t_min_mm / alpha
        else:
            d_start_auto = float("inf")
        d90 = float(np.percentile(d, 90))
        if d_start_auto > d90 or not np.isfinite(d_start_auto):
            d_start = float(d_start_fb)
        else:
            d_start = float(max(d_start_auto, np.min(d)))

        def _total_coating_volume(t_max_mm_val: float) -> float:
            if alpha <= 0.0 or t_max_mm_val <= t_min_mm:
                return t_min_mm * s_agg
            d_end_val = d_start + (t_max_mm_val - t_min_mm) / alpha
            t_arr = np.where(
                d <= d_start,
                t_min_mm,
                np.where(
                    d <= d_end_val, t_min_mm + alpha * (d - d_start), t_max_mm_val
                ),
            )
            return float(np.sum(s_i * t_arr))

        v_min_possible = _total_coating_volume(t_min_mm)
        v_max_possible = _total_coating_volume(t_max_bound_mm)
        if v_excess <= v_min_possible:
            t_min_mm = float(v_excess / s_agg) if s_agg > 0.0 else 0.0
            t_max_mm = float(t_min_mm)
            alpha = 0.0
            d_end_mm = float(d_start)
        elif v_excess >= v_max_possible:
            t_max_mm = float(t_max_bound_mm)
            d_end_mm = d_start + (t_max_mm - t_min_mm) / alpha
        else:
            lo, hi = (t_min_mm, t_max_bound_mm)
            for _ in range(30):
                mid = (lo + hi) / 2.0
                if _total_coating_volume(mid) < v_excess:
                    lo = mid
                else:
                    hi = mid
            t_max_mm = float((lo + hi) / 2.0)
            d_end_mm = d_start + (t_max_mm - t_min_mm) / alpha
        if alpha <= 0.0:
            t_i = np.full_like(d, t_min_mm)
        else:
            t_i = np.where(
                d <= d_start,
                t_min_mm,
                np.where(d <= d_end_mm, t_min_mm + alpha * (d - d_start), t_max_mm),
            )
    ev, margin, v_coating_actual = _surface_area_coating_volume(d, psi, bv, t_i)
    virtual_budget = domain_v - float(np.sum(ev))
    if virtual_budget < 0:
        raise ValueError(
            f"surface-area coating targets exceed the domain volume: sum(V_cell)={float(ev.sum()):.9g} > V_domain={domain_v:.9g}"
        )
    fine_mask = d < 1.2
    coarse_mask = d > 5.0
    pft_fine = float(np.mean(t_i[fine_mask])) * 1000 if np.any(fine_mask) else 0.0
    mft_coarse = float(np.mean(t_i[coarse_mask])) * 1000 if np.any(coarse_mask) else 0.0
    return CoatingResult(
        coating_mm=t_i,
        t_0_mm=float(t_min_mm),
        alpha=float(alpha),
        coating_volume=float(v_coating_actual),
        margins=margin,
        effective_volumes=ev,
        bare_volumes=bv.copy(),
        virtual_budget=float(virtual_budget),
        domain_volume=domain_v,
        packing_density=phi,
        pft_fine_um=pft_fine,
        mft_coarse_um=mft_coarse,
    )
