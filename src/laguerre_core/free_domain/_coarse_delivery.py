from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._bilateral_texture import (
    BilateralBasis,
    BilateralTextureSpec,
    bilateral_displace,
)
from laguerre_core.free_domain._carve import fan_vol_area

DEFAULT_L_MIN = 4
DEFAULT_L_MAX = 10
DEFAULT_AMP_MIN = 0.005
DEFAULT_AMP_MAX = 0.3
DEFAULT_AMP_GRID = 24
VOLUME_TOL = 1e-09


def star_volume_area(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> tuple[float, float]:
    vol, area = fan_vol_area(
        np.asarray(dirs, float),
        np.asarray(faces, np.int64),
        np.asarray(radii, float)[:, None],
    )
    return (
        float(np.asarray(vol).reshape(-1)[0]),
        float(np.asarray(area).reshape(-1)[0]),
    )


def sphericity(radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray) -> float:
    v, a = star_volume_area(radii, dirs, faces)
    return float(np.pi ** (1.0 / 3.0) * (6.0 * v) ** (2.0 / 3.0) / max(a, 1e-30))


def fit_bilateral_sphericity(
    r_base: np.ndarray,
    wall: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    volume: float,
    psi_target: float,
    seed: int,
    l_min: int = DEFAULT_L_MIN,
    l_max: int = DEFAULT_L_MAX,
    amp_min: float = DEFAULT_AMP_MIN,
    amp_max: float = DEFAULT_AMP_MAX,
    grid: int = DEFAULT_AMP_GRID,
) -> tuple[np.ndarray, dict]:
    r0 = np.asarray(r_base, float)
    wl = np.asarray(wall, float)
    v_t = float(volume)
    info: dict = {
        "status": "no_target",
        "amplitude_positive": 0.0,
        "amplitude_negative": 0.0,
        "psi": sphericity(r0, dirs, faces),
        "volume_rel_error": star_volume_area(r0, dirs, faces)[0] / v_t - 1.0,
        "wall_headroom_linear": float(np.median(wl / np.maximum(r0, 1e-30)) - 1.0),
    }
    if not np.isfinite(float(psi_target)):
        return (r0, info)
    best: tuple[float, np.ndarray, dict] | None = None
    for amp in np.linspace(float(amp_min), float(amp_max), max(int(grid), 2)):
        spec = BilateralTextureSpec(
            l_min=int(l_min),
            l_max=int(l_max),
            alpha=1.0,
            positive_cap=float(amp),
            max_amplitude=0.3,
        )
        basis = BilateralBasis.build(dirs, faces, spec)
        radii, raw = bilateral_displace(r0, wl, v_t, basis, seed=int(seed))
        psi = sphericity(radii, dirs, faces)
        score = abs(psi - float(psi_target))
        cand = {
            "status": str(raw.get("status", "unknown")),
            "amplitude_positive": float(raw.get("amplitude_positive", 0.0)),
            "amplitude_negative": float(raw.get("amplitude_negative", 0.0)),
            "psi": float(psi),
            "volume_rel_error": star_volume_area(radii, dirs, faces)[0] / v_t - 1.0,
            "wall_headroom_linear": float(np.median(wl / np.maximum(r0, 1e-30)) - 1.0),
        }
        if best is None or score < best[0]:
            best = (score, radii, cand)
    if best is None:
        return (r0, info)
    return (best[1], best[2])


def deliver_in_hull(
    r_coated: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    volume: float,
    seed: int,
    psi_target: float | None = None,
    mtd_target: float | None = None,
    mtd_positive_cap: float = 0.08,
    l_min: int = DEFAULT_L_MIN,
    l_max: int = DEFAULT_L_MAX,
    **fit_kwargs,
) -> tuple[np.ndarray, dict]:
    r_c = np.asarray(r_coated, float)
    v_c = star_volume_area(r_c, dirs, faces)[0]
    if not np.isfinite(v_c) or v_c <= 0.0:
        raise ValueError(
            f"deliver_in_hull: coating template star volume degenerate ({v_c!r})"
        )
    s = (float(volume) / v_c) ** (1.0 / 3.0)
    r_base = r_c * s
    v_base = star_volume_area(r_base, dirs, faces)[0]
    if abs(v_base / float(volume) - 1.0) > VOLUME_TOL:
        raise ValueError(
            f"deliver_in_hull: volume closure failed V/V_t − 1 = {v_base / float(volume) - 1.0:.3e} > {VOLUME_TOL:g}"
        )
    if mtd_target is not None:
        spec = BilateralTextureSpec(
            l_min=int(l_min),
            l_max=int(l_max),
            positive_cap=float(mtd_positive_cap),
            preserve_volume=True,
        )
        basis = BilateralBasis.build(dirs, faces, spec)
        radii, info = bilateral_displace(
            r_base,
            r_c,
            float(volume),
            basis,
            seed=int(seed),
            mtd_target=float(mtd_target),
        )
        info = {
            **info,
            "arm": "mtd",
            "target_mtd_over_r": float(mtd_target),
            "wall_headroom_linear": float(
                np.median(r_c / np.maximum(r_base, 1e-30)) - 1.0
            ),
        }
        if abs(float(info.get("volume_rel_error", 0.0))) > VOLUME_TOL:
            raise ValueError(
                f"deliver_in_hull: volume inaccurate after texture (V/V_t − 1 = {float(info.get('volume_rel_error', 0.0)):.3e} > {VOLUME_TOL:g})"
            )
        return (np.asarray(radii, float), info)
    if psi_target is None:
        raise ValueError(
            "deliver_in_hull: pass mtd_target (production) or psi_target (experimental branch)"
        )
    radii, info = fit_bilateral_sphericity(
        r_base,
        r_c,
        dirs,
        faces,
        volume=float(volume),
        psi_target=float(psi_target),
        seed=int(seed),
        **fit_kwargs,
    )
    info = {**info, "arm": "psi"}
    if abs(float(info["volume_rel_error"])) > VOLUME_TOL:
        raise ValueError(
            f"deliver_in_hull: volume inaccurate after texture (V/V_t − 1 = {float(info['volume_rel_error']):.3e} > {VOLUME_TOL:g})"
        )
    return (radii, info)


deliver_coated_template = deliver_in_hull
