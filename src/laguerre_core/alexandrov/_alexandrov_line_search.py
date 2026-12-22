from __future__ import annotations
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
import numpy as np
from laguerre_core.alexandrov._active_constraints import apply_weight_step
from laguerre_core.alexandrov._diagnostics import (
    _allowed_missing_cell_count,
    _allowed_zero_cell_count,
    _volume_metrics,
)
from laguerre_core.alexandrov._globalization import (
    progressive_gate_ramp,
    trust_region_rho,
)
from laguerre_core.alexandrov._validation import _cells_to_snapshot
from laguerre_core.contracts.protocols import EPS

if TYPE_CHECKING:
    from laguerre_core.alexandrov._alexandrov_config import AlexandrovWeightSolveConfig
    from laguerre_core.alexandrov._alexandrov_state import AlexandrovSnapshot
__all__ = ["run_alexandrov_line_search"]
TessellationFn = Callable[..., Sequence[object]]
_ZERO_VOLUME_TOL_FLOOR = 1e-12


def count_missing_real_cells(
    *,
    missing_ids,
    is_real_arr: np.ndarray,
    current_volumes: np.ndarray,
    stage_target: np.ndarray,
    starved_ratio: float,
) -> int:
    if len(missing_ids) == 0:
        return 0
    ids = np.asarray(missing_ids, dtype=np.int64)
    ids = ids[np.asarray(is_real_arr, dtype=bool)[ids]]
    if ids.size == 0:
        return 0
    if float(starved_ratio) > 0.0:
        cur = np.asarray(current_volumes, dtype=float)[ids]
        tgt = np.abs(np.asarray(stage_target, dtype=float)[ids])
        ids = ids[~(cur < float(starved_ratio) * np.maximum(tgt, EPS))]
    return int(ids.size)


def run_alexandrov_line_search(
    *,
    config: AlexandrovWeightSolveConfig,
    tessellation_fn: TessellationFn,
    logger: logging.Logger,
    points: np.ndarray,
    weights: np.ndarray,
    delta: np.ndarray,
    stage_target: np.ndarray,
    current_objective: float,
    current_snapshot: AlexandrovSnapshot,
    domain_spec: Mapping[str, object],
    predicted_reduction: float = 0.0,
    current_residual: np.ndarray | None = None,
    is_real: np.ndarray | None = None,
    stage_fraction: float = 1.0,
    frozen_overrides: dict[int, float] | None = None,
    frozen_offsets: dict[int, tuple[int, float, float]] | None = None,
    soft_pins: dict[int, tuple[int, float, float]] | None = None,
    max_trials: int | None = None,
) -> dict[str, Any]:
    scale = 1.0
    rejection_reason = "objective_not_improved"
    is_real_arr = (
        np.asarray(is_real, dtype=bool)
        if is_real is not None
        else np.ones(len(weights), dtype=bool)
    )
    _starved_ratio = float(getattr(config, "missing_cell_starved_ratio", 0.0) or 0.0)
    missing_real_current = count_missing_real_cells(
        missing_ids=current_snapshot.missing_cell_ids,
        is_real_arr=is_real_arr,
        current_volumes=np.asarray(current_snapshot.volumes, dtype=float),
        stage_target=stage_target,
        starved_ratio=_starved_ratio,
    )
    current_faces = int(current_snapshot.internal_face_count)
    if bool(getattr(config, "progressive_line_search", True)):
        ramp = progressive_gate_ramp(
            stage_fraction=float(stage_fraction),
            ramp_start=float(getattr(config, "progressive_ls_ramp_start", 0.0)),
            ramp_end=float(getattr(config, "progressive_ls_ramp_end", 0.25)),
        )
        effective_face_ratio = (
            ramp * float(config.trust_face_collapse_ratio) + (1.0 - ramp) * 0.0
        )
        effective_vanish_limit = (
            ramp * float(config.vanishing_cell_increase_limit) + (1.0 - ramp) * 2.0
        )
        effective_rho_accept = ramp * float(config.trust_rho_accept)
    else:
        effective_face_ratio = float(config.trust_face_collapse_ratio)
        effective_vanish_limit = float(config.vanishing_cell_increase_limit)
        effective_rho_accept = float(config.trust_rho_accept)
    allowed_missing = _allowed_missing_cell_count(
        current_missing_count=missing_real_current,
        total_count=int(np.sum(is_real_arr)),
        max_increase_fraction=float(effective_vanish_limit),
    ) + max(0, int(getattr(config, "missing_cell_absolute_slack", 0) or 0))
    zero_tol = max(
        float(getattr(config, "zero_volume_tolerance", 0.0) or 0.0),
        _ZERO_VOLUME_TOL_FLOOR,
    )
    zero_limit_cfg = getattr(config, "zero_cell_increase_limit", None)
    zero_gate_on = zero_limit_cfg is not None
    zero_limit = (
        float(effective_vanish_limit)
        if zero_limit_cfg is None
        else float(zero_limit_cfg)
    )
    zero_slack = max(0, int(getattr(config, "zero_cell_absolute_slack", 1)))
    missing_now = np.zeros(len(weights), dtype=bool)
    if current_snapshot.missing_cell_ids:
        missing_now[np.asarray(current_snapshot.missing_cell_ids, dtype=np.int64)] = (
            True
        )
    zero_real_current = int(
        np.count_nonzero(
            (np.asarray(current_snapshot.volumes, dtype=float) <= zero_tol)
            & ~missing_now
            & is_real_arr
        )
    )
    allowed_zero = (
        _allowed_zero_cell_count(
            current_zero_count=zero_real_current,
            total_count=int(np.sum(is_real_arr)),
            max_increase_fraction=zero_limit,
        )
        + zero_slack
    )
    face_collapse_threshold = (
        max(int(current_faces * effective_face_ratio), 1)
        if effective_face_ratio > 0
        else 0
    )
    history: list[dict] = []
    consecutive_rho_too_low = 0
    consecutive_flat = 0
    _consec_flat_max = int(getattr(config, "max_consecutive_flat_rejections", 0))
    _max_trials = (
        int(config.max_line_search_steps)
        if max_trials is None
        else max(int(max_trials), 1)
    )
    for _ in range(_max_trials):
        trial_weights = apply_weight_step(
            weights=weights,
            delta=delta,
            scale=scale,
            frozen_overrides=frozen_overrides,
            frozen_offsets=frozen_offsets,
        )
        trial_cells = tessellation_fn(
            points=points,
            weights=trial_weights,
            domain_spec=dict(domain_spec),
            logger=logger,
        )
        trial_snapshot = _cells_to_snapshot(cells=trial_cells, count=len(weights))
        trial_missing_real = count_missing_real_cells(
            missing_ids=trial_snapshot.missing_cell_ids,
            is_real_arr=is_real_arr,
            current_volumes=current_snapshot.volumes,
            stage_target=stage_target,
            starved_ratio=_starved_ratio,
        )
        if trial_missing_real > allowed_missing:
            rejection_reason = (
                f"missing_cell_increase({trial_missing_real}>{allowed_missing})"
            )
            history.append(
                {
                    "scale": float(scale),
                    "rejection": rejection_reason,
                    "real_missing": trial_missing_real,
                    "allowed": int(allowed_missing),
                }
            )
            scale *= float(config.line_search_shrink)
            consecutive_rho_too_low = 0
            consecutive_flat = 0
            continue
        if zero_gate_on:
            trial_missing_now = np.zeros(len(weights), dtype=bool)
            if trial_snapshot.missing_cell_ids:
                trial_missing_now[
                    np.asarray(trial_snapshot.missing_cell_ids, dtype=np.int64)
                ] = True
            trial_zero_real = int(
                np.count_nonzero(
                    (np.asarray(trial_snapshot.volumes, dtype=float) <= zero_tol)
                    & ~trial_missing_now
                    & is_real_arr
                )
            )
            if trial_zero_real > allowed_zero:
                rejection_reason = (
                    f"zero_volume_cell_increase({trial_zero_real}>{allowed_zero})"
                )
                history.append(
                    {
                        "scale": float(scale),
                        "rejection": rejection_reason,
                        "real_zero": trial_zero_real,
                        "allowed": int(allowed_zero),
                    }
                )
                scale *= float(config.line_search_shrink)
                consecutive_rho_too_low = 0
                consecutive_flat = 0
                continue
        if (
            face_collapse_threshold > 0
            and trial_snapshot.internal_face_count < face_collapse_threshold
            and (current_faces > 0)
        ):
            rejection_reason = f"face_collapse({trial_snapshot.internal_face_count}<{face_collapse_threshold})"
            history.append(
                {
                    "scale": float(scale),
                    "rejection": rejection_reason,
                    "trial_faces": trial_snapshot.internal_face_count,
                    "threshold": int(face_collapse_threshold),
                }
            )
            scale *= float(config.line_search_shrink)
            consecutive_rho_too_low = 0
            consecutive_flat = 0
            continue
        trial_metrics = _volume_metrics(stage_target, trial_snapshot.volumes)
        if is_real is not None:
            real_idx = np.flatnonzero(is_real_arr)
            trial_obj_real = 0.5 * float(
                np.mean(
                    (
                        (trial_snapshot.volumes[real_idx] - stage_target[real_idx])
                        / np.maximum(np.abs(stage_target[real_idx]), EPS)
                    )
                    ** 2
                )
            )
            curr_obj_real = 0.5 * float(
                np.mean(
                    (
                        (current_snapshot.volumes[real_idx] - stage_target[real_idx])
                        / np.maximum(np.abs(stage_target[real_idx]), EPS)
                    )
                    ** 2
                )
            )
            objective_improved = trial_obj_real + 1e-15 < curr_obj_real
            trial_obj_val = trial_obj_real
            obj_delta = trial_obj_real - curr_obj_real
        else:
            objective_improved = float(trial_metrics["objective"]) + 1e-15 < float(
                current_objective
            )
            trial_obj_val = float(trial_metrics["objective"])
            obj_delta = float(trial_metrics["objective"]) - float(current_objective)
        if not objective_improved:
            rejection_reason = f"objective_not_improved(Δ={obj_delta:+.4f})"
            history.append(
                {
                    "scale": float(scale),
                    "rejection": rejection_reason,
                    "obj_before": float(
                        curr_obj_real if is_real is not None else current_objective
                    ),
                    "obj_after": float(trial_obj_val),
                }
            )
            if _consec_flat_max > 0:
                if abs(obj_delta) < 1e-08:
                    consecutive_flat += 1
                    if consecutive_flat >= _consec_flat_max:
                        rejection_reason = (
                            f"early_exit_consecutive_flat_{_consec_flat_max}"
                        )
                        history.append(
                            {"scale": float(scale), "rejection": rejection_reason}
                        )
                        break
                else:
                    consecutive_flat = 0
            if abs(obj_delta) < 1e-15 and scale >= 1.0:
                break
            scale *= float(config.line_search_shrink)
            consecutive_rho_too_low = 0
            continue
        if objective_improved:
            if soft_pins:
                rho = 1.0
            else:
                rho = trust_region_rho(
                    old_residual=current_residual
                    if current_residual is not None
                    else np.zeros(0),
                    new_residual=stage_target - trial_snapshot.volumes,
                    step=float(scale) * np.asarray(delta, dtype=float),
                    predicted_reduction=predicted_reduction * scale * (2.0 - scale),
                    real_idx=real_idx
                    if is_real is not None and len(real_idx) > 0
                    else None,
                )
            if rho < float(effective_rho_accept) and predicted_reduction > EPS:
                rejection_reason = f"rho_too_low({rho:.4f}<{effective_rho_accept:.4f})"
                history.append(
                    {
                        "scale": float(scale),
                        "rejection": rejection_reason,
                        "rho": float(rho),
                    }
                )
                scale *= float(config.line_search_shrink)
                consecutive_rho_too_low += 1
                consecutive_flat = 0
                _max_rtl = int(getattr(config, "max_consecutive_rho_too_low", 4))
                if consecutive_rho_too_low >= _max_rtl:
                    history.append(
                        {
                            "scale": float(scale),
                            "rejection": f"early_exit_consecutive_rho_too_low>={_max_rtl}",
                            "rho": float(rho),
                        }
                    )
                    break
                continue
            history.append({"scale": float(scale), "rejection": "accepted"})
            return {
                "accepted": True,
                "scale": float(scale),
                "weights": trial_weights,
                "cells": trial_cells,
                "snapshot": trial_snapshot,
                "reason": "accepted",
                "rho": float(rho),
                "predicted_reduction": float(predicted_reduction),
                "ls_history": history,
            }
    logger.warning(
        "LS FAILED after %d attempts: pred_reduction=%.1f curr_obj=%.4f sf=%.3f",
        len(history),
        predicted_reduction,
        float(current_objective),
        float(stage_fraction),
    )
    for _, h in enumerate(history):
        logger.warning("  scale=%.4f → %s", h["scale"], h["rejection"])
    return {
        "accepted": False,
        "reason": str(rejection_reason),
        "current_missing_cell_count": int(missing_real_current),
        "allowed_missing_cell_count": int(allowed_missing),
        "current_zero_cell_count": int(zero_real_current),
        "allowed_zero_cell_count": int(allowed_zero),
        "zero_gate": bool(zero_gate_on),
        "rho": 0.0,
        "predicted_reduction": float(predicted_reduction),
        "ls_history": history,
    }
