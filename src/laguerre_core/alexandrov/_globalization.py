from __future__ import annotations
import numpy as np
from laguerre_core.contracts.protocols import EPS

__all__ = [
    "picard_direction",
    "jacobi_direction",
    "energy_decrease",
    "trust_region_rho",
    "stage_fractions",
    "interpolate_stage_target",
    "progressive_gate_ramp",
]


def picard_direction(
    *,
    current_volumes: np.ndarray,
    target_volumes: np.ndarray,
    active_mask: np.ndarray | None = None,
    gauge_free: bool = True,
    step_size: float = 1.0,
    clip_ratio: tuple[float, float] = (0.1, 10.0),
) -> np.ndarray:
    cv = np.asarray(current_volumes, dtype=float)
    tv = np.asarray(target_volumes, dtype=float)
    n = len(cv)
    if n == 0:
        return np.array([], dtype=float)
    if active_mask is None:
        active_mask = np.ones(n, dtype=bool)
    active = np.asarray(active_mask, dtype=bool)
    ratio = tv / np.maximum(cv, EPS)
    lo, hi = (float(clip_ratio[0]), float(clip_ratio[1]))
    log_ratio = np.log(np.clip(ratio, lo, hi))
    delta = float(step_size) * log_ratio
    if gauge_free:
        delta -= float(np.mean(delta[active]))
    delta[~active] = 0.0
    return np.asarray(delta, dtype=float)


def jacobi_direction(
    *,
    current_volumes: np.ndarray,
    target_volumes: np.ndarray,
    jacobian_diag: np.ndarray,
    active_mask: np.ndarray | None = None,
    gauge_free: bool = True,
    step_size: float = 1.0,
    step_clip: float = 4.6,
) -> np.ndarray:
    cv = np.asarray(current_volumes, dtype=float)
    tv = np.asarray(target_volumes, dtype=float)
    n = len(cv)
    if n == 0:
        return np.array([], dtype=float)
    if active_mask is None:
        active_mask = np.ones(n, dtype=bool)
    active = np.asarray(active_mask, dtype=bool)
    diag = np.abs(np.asarray(jacobian_diag, dtype=float))
    raw = (tv - cv) / np.maximum(diag, EPS)
    delta = float(step_size) * np.clip(raw, -float(step_clip), float(step_clip))
    if gauge_free:
        delta -= float(np.mean(delta[active]))
    delta[~active] = 0.0
    return np.asarray(delta, dtype=float)


def energy_decrease(
    *,
    old_residual: np.ndarray,
    new_residual: np.ndarray,
    step: np.ndarray,
    real_idx: np.ndarray | None = None,
) -> float:
    r_old = np.asarray(old_residual, dtype=float)
    r_new = np.asarray(new_residual, dtype=float)
    dw = np.asarray(step, dtype=float)
    if len(r_old) == 0 or len(dw) == 0:
        return 0.0
    if real_idx is not None and len(real_idx) > 0:
        return 0.5 * float(np.dot(r_old[real_idx] + r_new[real_idx], dw[real_idx]))
    return 0.5 * float(np.dot(r_old + r_new, dw))


def trust_region_rho(
    *,
    old_residual: np.ndarray,
    new_residual: np.ndarray,
    step: np.ndarray,
    predicted_reduction: float,
    real_idx: np.ndarray | None = None,
) -> float:
    if predicted_reduction <= EPS:
        return 1.0
    if len(np.asarray(old_residual)) == 0 or len(np.asarray(step)) == 0:
        return 1.0
    actual = energy_decrease(
        old_residual=old_residual,
        new_residual=new_residual,
        step=step,
        real_idx=real_idx,
    )
    return max(actual, 0.0) / max(float(predicted_reduction), EPS)


def stage_fractions(n_steps: int, *, power: float = 1.0) -> list[float]:
    n = max(int(n_steps), 1)
    p = max(float(power), 1.0)
    return [float((k / n) ** p) for k in range(1, n + 1)]


def interpolate_stage_target(
    *, base: np.ndarray, target: np.ndarray, fraction: float, mode: str = "linear"
) -> np.ndarray:
    base_arr = np.asarray(base, dtype=float)
    target_arr = np.asarray(target, dtype=float)
    f = float(fraction)
    if str(mode) == "log_volume":
        vol_sum = float(np.sum(target_arr))
        log_base = np.log(np.maximum(base_arr, EPS))
        log_target = np.log(np.maximum(target_arr, EPS))
        raw = np.exp((1.0 - f) * log_base + f * log_target)
        raw_sum = float(np.sum(raw))
        if raw_sum > EPS:
            return np.asarray(vol_sum * raw / raw_sum, dtype=float)
    return np.asarray((1.0 - f) * base_arr + f * target_arr, dtype=float)


def progressive_gate_ramp(
    *, stage_fraction: float, ramp_start: float = 0.0, ramp_end: float = 0.25
) -> float:
    sf = float(stage_fraction)
    rs = float(ramp_start)
    re = float(ramp_end)
    if re > rs:
        return float(np.clip((sf - rs) / (re - rs), 0.0, 1.0))
    return 0.0 if sf < rs else 1.0
