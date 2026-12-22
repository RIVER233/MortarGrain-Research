from __future__ import annotations
from typing import TYPE_CHECKING, Any
import numpy as np

if TYPE_CHECKING:
    from laguerre_core.alexandrov._alexandrov_config import AlexandrovWeightSolveConfig
__all__ = [
    "_allowed_missing_cell_count",
    "_allowed_zero_cell_count",
    "_volume_metrics",
    "_is_converged",
    "_auto_continuation_steps",
    "plan_continuation_steps",
    "retry_fallback_steps",
    "solid_fraction_of",
    "_diameter_span_ratio",
    "_volume_span_ratio",
    "_continuation_policy",
    "_interpolate_stage_target",
    "interpolate_stage_target_with_overreach",
]
from laguerre_core.contracts.protocols import EPS


def _allowed_missing_cell_count(
    *, current_missing_count: int, total_count: int, max_increase_fraction: float
) -> int:
    current_missing = max(int(current_missing_count), 0)
    n_total = max(int(total_count), 0)
    if current_missing >= n_total:
        return n_total
    limit = float(max_increase_fraction)
    if current_missing <= 0 or not np.isfinite(limit) or limit <= 0.0:
        return current_missing
    return min(n_total, current_missing + int(np.ceil(limit * current_missing)))


def _allowed_zero_cell_count(
    *, current_zero_count: int, total_count: int, max_increase_fraction: float
) -> int:
    return _allowed_missing_cell_count(
        current_missing_count=current_zero_count,
        total_count=total_count,
        max_increase_fraction=max_increase_fraction,
    )


def _volume_metrics(target: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    target_arr = np.asarray(target, dtype=float)
    actual_arr = np.asarray(actual, dtype=float)
    residual = actual_arr - target_arr
    rel = residual / np.maximum(np.abs(target_arr), EPS)
    return {
        "objective": float(0.5 * np.mean(rel * rel)),
        "rms_rel_error": float(np.sqrt(np.mean(rel * rel))),
        "max_abs_rel_error": float(np.max(np.abs(rel))),
        "max_abs_volume_error": float(np.max(np.abs(residual))),
        "residual_l2": float(np.linalg.norm(residual)),
        "target_total": float(np.sum(target_arr)),
        "actual_total": float(np.sum(actual_arr)),
    }


def _auto_continuation_steps(
    n: int,
    *,
    span_ratio: float | None = None,
    power: float = 1.0,
    max_jump: float = 0.06,
) -> int:
    n_val = max(int(n), 1)
    if n_val < 500:
        base = 6
    elif n_val < 5000:
        base = 10
    else:
        base = 14
    p = max(float(power), 0.5)
    if span_ratio is not None and span_ratio > 1.0:
        span_mult = 1.0 + 0.5 * np.log10(float(span_ratio))
        span_mult = max(1.0, min(2.5, span_mult))
    else:
        span_mult = 1.0
    jump_steps = int(np.ceil(p / float(max_jump)))
    steps = max(int(base * span_mult), jump_steps)
    return max(6, min(50, steps))


def _is_converged(
    *,
    target: np.ndarray,
    actual: np.ndarray,
    config: AlexandrovWeightSolveConfig,
    real_mask: np.ndarray | None = None,
) -> bool:
    if real_mask is not None:
        _rm = np.asarray(real_mask, dtype=bool)
        _target = target[_rm]
        _actual = actual[_rm]
    else:
        _target = target
        _actual = actual
    metrics = _volume_metrics(_target, _actual)
    if metrics["rms_rel_error"] > float(config.rms_rel_tolerance):
        return False
    floor = float(getattr(config, "max_rel_abs_floor_mm3", 0.0) or 0.0)
    if floor > 0.0:
        _res = np.asarray(_actual, dtype=float) - np.asarray(_target, dtype=float)
        _rel = _res / np.maximum(np.abs(np.asarray(_target, dtype=float)), EPS)
        if bool(
            np.any(
                (np.abs(_rel) > float(config.max_abs_rel_tolerance))
                & (np.abs(_res) > floor)
            )
        ):
            return False
    elif metrics["max_abs_rel_error"] > float(config.max_abs_rel_tolerance) or metrics[
        "max_abs_volume_error"
    ] > float(config.absolute_volume_tolerance):
        return False
    _agg_tol = float(getattr(config, "aggregate_rel_tolerance", 0.0) or 0.0)
    if _agg_tol > 0.0:
        _tot_t = float(np.sum(np.asarray(target, dtype=float)))
        _tot_a = float(np.sum(np.asarray(actual, dtype=float)))
        if _tot_t and abs(_tot_a / _tot_t - 1.0) > _agg_tol:
            return False
    return True


def _resolve_stage_tolerance(
    schedule: list | None, stage_fraction: float, default_tol: float
) -> float:
    if not schedule:
        return default_tol
    sched = sorted(schedule, key=lambda x: float(x[0]))
    sf = float(stage_fraction)
    if sf <= sched[0][0]:
        return float(sched[0][1])
    if sf >= sched[-1][0]:
        return float(sched[-1][1])
    for i in range(len(sched) - 1):
        f_lo, t_lo = (float(sched[i][0]), float(sched[i][1]))
        f_hi, t_hi = (float(sched[i + 1][0]), float(sched[i + 1][1]))
        if f_lo <= sf <= f_hi:
            alpha = (sf - f_lo) / max(f_hi - f_lo, 1e-12)
            return t_lo + alpha * (t_hi - t_lo)
    return default_tol


def _interpolate_stage_target(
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


def interpolate_stage_target_with_overreach(
    *,
    base: np.ndarray,
    target: np.ndarray,
    fraction: float,
    mode: str = "linear",
    overreach_gids: np.ndarray | None,
    boost: float,
) -> np.ndarray:
    _boost = float(boost)
    if not _boost > 0.0 or not np.isfinite(_boost):
        return _interpolate_stage_target(
            base=base, target=target, fraction=fraction, mode=mode
        )
    plain = _interpolate_stage_target(
        base=base, target=target, fraction=fraction, mode=mode
    )
    _gids = (
        np.asarray(overreach_gids, dtype=int) if overreach_gids is not None else None
    )
    if _gids is None or _gids.size == 0:
        return plain
    _f = float(fraction)
    f_member = min(_f * (1.0 + (_boost - 1.0) * _f), 1.0)
    if abs(f_member - _f) < 1e-12:
        return plain
    over = _interpolate_stage_target(
        base=base, target=target, fraction=f_member, mode=mode
    )
    out = np.asarray(plain, dtype=float).copy()
    out[_gids] = over[_gids]
    return out


def _diameter_span_ratio(diameters: Any, is_real_arr: Any) -> float | None:
    if diameters is None:
        return None
    _d = np.asarray(diameters, dtype=float)
    if is_real_arr is not None:
        _mask = np.asarray(is_real_arr, dtype=bool)
        if _mask.shape == _d.shape:
            _d = _d[_mask]
    _d = _d[_d > 1e-09]
    if _d.size < 2:
        return None
    return float(np.max(_d) / np.min(_d))


def _volume_span_ratio(target: np.ndarray, is_real_arr: Any) -> float | None:
    if target is None:
        return None
    _t = np.asarray(target, dtype=float)
    if is_real_arr is not None:
        _mask = np.asarray(is_real_arr, dtype=bool)
        if _mask.shape == _t.shape:
            _t = _t[_mask]
    _t = _t[_t > 0.0]
    if _t.size < 2:
        return None
    return float((np.max(_t) / np.min(_t)) ** (1.0 / 3.0))


def solid_fraction_of(target: np.ndarray, is_real_arr: np.ndarray | None) -> float:
    _t = np.asarray(target, dtype=float)
    _total = float(np.sum(_t))
    if _total <= 0.0 or not np.isfinite(_total):
        return 1.0
    if is_real_arr is None:
        return 1.0
    _mask = np.asarray(is_real_arr, dtype=bool)
    if _mask.shape != _t.shape:
        return 1.0
    return float(np.clip(float(np.sum(_t[_mask])) / _total, 0.0, 1.0))


def _continuation_policy(alex_cfg: Any) -> str:
    policy = str(getattr(alex_cfg, "continuation_steps_policy", "fixed") or "fixed")
    policy = policy.strip().lower()
    if policy == "fixed" and bool(getattr(alex_cfg, "continuation_steps_auto", False)):
        return "legacy"
    if policy in ("fixed", "legacy", "auto"):
        return policy
    return "fixed"


_SPAN_BANDS: tuple[tuple[float, int], ...] = ((8.0, 6), (25.0, 8), (float("inf"), 10))
_SOLID_BANDS: tuple[tuple[float, int], ...] = ((0.88, 2), (0.75, 1), (0.0, 0))
_SIZE_BANDS: tuple[tuple[float, int], ...] = (
    (20000.0, 0),
    (60000.0, 1),
    (200000.0, 2),
    (float("inf"), 3),
)
_MIN_CONTINUATION_STEPS = 4
_MAX_CONTINUATION_STEPS = 40


def _band(value: float, bands: tuple[tuple[float, int], ...]) -> int:
    for limit, bump in bands:
        if value <= limit:
            return bump
    return bands[-1][1]


def plan_continuation_steps(
    *, solid_fraction: float | None, n_cells: int, span_ratio: float | None
) -> int:
    _span = float(span_ratio) if span_ratio is not None else float("inf")
    if not np.isfinite(_span):
        _span = float("inf")
    _solid = 1.0 if solid_fraction is None else float(solid_fraction)
    if not np.isfinite(_solid):
        _solid = 1.0
    steps = _band(max(_span, 0.0), _SPAN_BANDS)
    if _solid >= _SOLID_BANDS[0][0]:
        steps += _SOLID_BANDS[0][1]
    elif _solid >= _SOLID_BANDS[1][0]:
        steps += _SOLID_BANDS[1][1]
    steps += _band(float(max(int(n_cells), 1)), _SIZE_BANDS)
    return int(max(_MIN_CONTINUATION_STEPS, min(_MAX_CONTINUATION_STEPS, steps)))


def retry_fallback_steps(nominal_steps: int) -> int:
    nominal = int(nominal_steps)
    fallback = max(nominal + 4, -(-nominal * 3 // 2))
    return int(max(_MIN_CONTINUATION_STEPS, min(_MAX_CONTINUATION_STEPS, fallback)))
