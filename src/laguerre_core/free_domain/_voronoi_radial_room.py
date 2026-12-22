from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
from laguerre_core.free_domain._carve import fan_vol_area
from laguerre_core.free_domain._joint_texture import JointTextureFit
from laguerre_core.free_domain._morphology_calibration import (
    MorphologyTextureControl,
    resolve_texture_amplitude,
)

__all__ = ["VoronoiRadialRoomResult", "solve_voronoi_radial_room"]


@dataclass(frozen=True)
class VoronoiRadialRoomResult:
    radii: np.ndarray
    anchor: np.ndarray
    room_radii: np.ndarray
    field: np.ndarray
    volume: float
    capacity: float
    amplitude: float
    scale: float
    diagnostics: dict


def _volume(radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray) -> float:
    return float(fan_vol_area(dirs, faces, np.asarray(radii, float)[:, None])[0][0])


def solve_voronoi_radial_room(
    rooms,
    cell: int,
    tex,
    target_volume: float,
    seed: int,
    *,
    amplitude: float = 0.1,
    anchor: np.ndarray | None = None,
    spectral_slope: float = 1.2,
    target_mtd_over_r: float | None = None,
    texture_control: MorphologyTextureControl | None = None,
) -> VoronoiRadialRoomResult:
    d = np.asarray(tex.dirs, float)
    f = np.asarray(tex.faces, np.int64)
    o = np.asarray(rooms.centroid[int(cell)] if anchor is None else anchor, float)
    cap = np.asarray(rooms.radial(int(cell), d, o), float)
    if cap.shape != (len(d),) or not np.all(np.isfinite(cap)) or np.any(cap <= 0.0):
        raise ValueError(
            "Voronoi room has a non-positive or non-finite radial envelope"
        )
    target = float(target_volume)
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target_volume must be positive and finite")
    capacity = _volume(cap, d, f)
    if capacity < target * (1.0 - 1e-12):
        raise ValueError(f"room capacity {capacity:.12g} is below target {target:.12g}")
    control = texture_control or MorphologyTextureControl(
        base_amplitude=float(amplitude)
    )
    resolved_amplitude, amplitude_info = resolve_texture_amplitude(
        target_mtd_over_r, control
    )
    fit = JointTextureFit(tex, int(seed), 0.2)
    degrees = np.asarray(fit.degrees, float)
    field = fit.fields @ np.maximum(degrees, 1.0) ** (-float(spectral_slope))
    field = (field - float(field.mean())) / max(float(field.std()), 1e-12)
    raw = cap * np.exp(resolved_amplitude * field)

    def closed(scale: float) -> np.ndarray:
        return np.minimum(cap, float(scale) * raw)

    def residual(scale: float) -> float:
        return _volume(closed(scale), d, f) - target

    hi = float(np.max(cap / np.maximum(raw, 1e-30)))
    if residual(hi) < -target * 1e-10:
        raise ValueError("room closure could not reach target volume")
    lo = 0.0
    scale = brentq(residual, lo, hi, xtol=1e-13, rtol=1e-13)
    radii = closed(scale)
    volume = _volume(radii, d, f)
    diagnostics = {
        "status": "ok",
        "route": "voronoi_radial_room",
        "seed": int(seed),
        "cell": int(cell),
        "target_volume": target,
        "volume_relative_error": volume / target - 1.0,
        "capacity_mm3": capacity,
        "room_fill_fraction": target / capacity,
        "max_room_residual_mm": float(np.max(radii - cap)),
        "field_mean": float(field.mean()),
        "field_std": float(field.std()),
        "spectral_slope": float(spectral_slope),
        "amplitude": float(resolved_amplitude),
        **amplitude_info,
    }
    return VoronoiRadialRoomResult(
        radii=radii,
        anchor=o.copy(),
        room_radii=cap,
        field=field,
        volume=volume,
        capacity=capacity,
        amplitude=float(resolved_amplitude),
        scale=float(scale),
        diagnostics=diagnostics,
    )
