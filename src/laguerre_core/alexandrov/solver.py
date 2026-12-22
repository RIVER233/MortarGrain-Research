from __future__ import annotations
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any
import numpy as np
from scipy.sparse import eye

__all__ = [
    "AlexandrovSnapshot",
    "AlexandrovIterationReport",
    "AlexandrovWeightSolveConfig",
    "AlexandrovWeightSolveResult",
    "AlexandrovWeightSolver",
    "build_weight_jacobian_from_cells",
    "estimate_initial_weights",
    "estimate_initial_weights_geometric",
]
from laguerre_core.contracts.protocols import EPS

TessellationFn = Callable[..., Sequence[object]]
from laguerre_core.alexandrov._active_constraints import (
    normalize_initial_weights,
    resolve_frozen_overrides,
)
from laguerre_core.alexandrov._alexandrov_config import AlexandrovWeightSolveConfig
from laguerre_core.alexandrov._alexandrov_line_search import run_alexandrov_line_search
from laguerre_core.alexandrov._alexandrov_state import (
    AlexandrovIterationReport,
    AlexandrovSnapshot,
    AlexandrovWeightSolveResult,
)
from laguerre_core.alexandrov._diagnostics import (
    _allowed_missing_cell_count,
    _auto_continuation_steps,
    _continuation_policy,
    _interpolate_stage_target,
    _is_converged,
    _volume_metrics,
    _volume_span_ratio,
    interpolate_stage_target_with_overreach,
    plan_continuation_steps,
    retry_fallback_steps,
    solid_fraction_of,
)
from laguerre_core.alexandrov._globalization import (
    progressive_gate_ramp,
    trust_region_rho,
)
from laguerre_core.alexandrov._jacobian import (
    _build_weight_jacobian,
    _polygon_area_3d,
    build_weight_jacobian_from_cells,
)
from laguerre_core.alexandrov._linear_solve import (
    _apply_trust_radius,
    _solve_weight_step,
)
from laguerre_core.alexandrov._validation import (
    _cells_to_snapshot,
    _normalize_weights,
    _stage_fractions,
    _validate_points,
    _validate_target_sum,
    _validate_target_volumes,
    _validate_weights,
    estimate_initial_weights,
    estimate_initial_weights_geometric,
)


def residual_damping_floor(config, residual: np.ndarray, target: np.ndarray) -> float:
    base = float(getattr(config, "damping_min", 0.0))
    alpha = float(getattr(config, "damping_floor_rel", 0.0))
    if alpha <= 0.0:
        return base
    tv = np.asarray(target, dtype=float)
    tv = tv[tv > 0.0]
    if tv.size == 0:
        return base
    l2 = float(np.median(tv)) ** (2.0 / 3.0) * (6.0 / np.pi) ** (2.0 / 3.0)
    r_inf = (
        float(np.max(np.abs(np.asarray(residual, dtype=float))))
        if len(residual)
        else 0.0
    )
    floor = alpha * r_inf / max(l2, 1e-300)
    return max(base, float(getattr(config, "damping_floor_abs_min", 1e-12)), floor)


class AlexandrovWeightSolver:
    def __init__(
        self,
        *,
        config: AlexandrovWeightSolveConfig | None = None,
        tessellation_fn: TessellationFn | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config or AlexandrovWeightSolveConfig()
        if tessellation_fn is None:
            from laguerre_core.tessellation.tessellation_backend import (
                run_geogram_tessellation as _run,
            )

            self.tessellation_fn = _run
        else:
            self.tessellation_fn = tessellation_fn
        self.logger = logger or logging.getLogger(__name__)

    def solve(
        self,
        *,
        target_volumes: np.ndarray,
        points: np.ndarray,
        initial_weights: np.ndarray,
        domain_spec: Mapping[str, object],
        active_mask: np.ndarray | None = None,
        frozen_weights: np.ndarray | None = None,
        frozen_offsets: dict[int, tuple[int, float, float]] | None = None,
        soft_pins: dict[int, tuple[int, float, float]] | None = None,
        is_real: np.ndarray | None = None,
    ) -> AlexandrovWeightSolveResult:
        target = _validate_target_volumes(target_volumes)
        points_arr = _validate_points(points, expected_len=len(target))
        weights = _validate_weights(initial_weights, expected_len=len(target)).copy()
        _validate_target_sum(
            target_volumes=target, domain_spec=domain_spec, config=self.config
        )
        n_total = len(target)
        _real_mask = np.asarray(is_real, dtype=bool) if is_real is not None else None
        if active_mask is None:
            active_mask = np.ones(n_total, dtype=bool)
        else:
            active_mask = np.asarray(active_mask, dtype=bool)
            if len(active_mask) != n_total:
                raise ValueError(
                    f"active_mask length {len(active_mask)} != n_total {n_total}"
                )
        active_indices = np.flatnonzero(active_mask).astype(int)
        n_active = int(len(active_indices))
        if n_active == 0:
            raise ValueError("active_mask must have at least one True entry")
        frozen_overrides = resolve_frozen_overrides(
            active_mask=active_mask,
            initial_weights=weights,
            frozen_weights=frozen_weights,
        )
        for idx, val in frozen_overrides.items():
            weights[int(idx)] = float(val)
        weights = normalize_initial_weights(weights, frozen_overrides=frozen_overrides)
        initial_weights_used = weights.copy()
        self._eval_count = 0
        self._counted_tessellation = self._counting_tessellation_fn()
        initial_cells = self._run_cells(
            points=points_arr, weights=weights, domain_spec=domain_spec
        )
        initial_snapshot = _cells_to_snapshot(cells=initial_cells, count=n_total)
        base_volumes = initial_snapshot.volumes.copy()
        current_cells = initial_cells
        current_snapshot = initial_snapshot
        reports: list[AlexandrovIterationReport] = []
        gate_rejections = {"zero_volume_cell_increase": 0, "missing_cell_increase": 0}
        stage_eval_budget_hits = 0
        stage_break_reasons: dict[int, str] = {}
        _stage_stats: list[dict[str, object]] = []
        max_stage_evals = int(getattr(self.config, "max_stage_evals", 0))
        if max_stage_evals == 0:
            _ratio = float(getattr(self.config, "stage_eval_budget_ratio", 4.0))
            max_stage_evals = (
                int(np.ceil(_ratio * int(self.config.max_stage_iter)))
                if _ratio > 0
                else -1
            )
        reason = "max_stage_iter_reached"
        damping = float(self.config.damping_initial)
        trust_radius = min(
            float(self.config.trust_radius_initial),
            float(self.config.max_weight_step_norm),
        )
        line_search_failure_reason = "line_search_failed"
        _cs_policy = str(
            getattr(self.config, "continuation_steps_policy", "auto") or "auto"
        )
        if bool(self.config.continuation_steps_auto) or _cs_policy == "legacy":
            continuation_steps = _auto_continuation_steps(
                n_active if frozen_overrides else n_total
            )
        elif _cs_policy == "fixed":
            continuation_steps = int(self.config.continuation_steps)
        else:
            continuation_steps = plan_continuation_steps(
                solid_fraction=solid_fraction_of(target, is_real),
                n_cells=int(n_active if frozen_overrides else n_total),
                span_ratio=_volume_span_ratio(target, is_real),
            )
        if getattr(self.config, "spectral_diagnostics", False):
            try:
                from laguerre_core.packing.diagnostics._graph_spectral import (
                    run_if_enabled as _run_spectral,
                )

                _run_spectral(
                    solver_config=self.config,
                    current_cells=current_cells,
                    points_arr=points_arr,
                    n_total=n_total,
                    is_real=is_real
                    if is_real is not None
                    else np.ones(n_total, dtype=bool),
                    logger=None,
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as _spec_err:
                import sys as _sys
                import traceback as _tb

                _msg = f"Spectral diagnostics failed: {_spec_err}\n{_tb.format_exc()}"
                print(_msg, file=_sys.stderr)
        if _is_converged(
            target=target,
            actual=current_snapshot.volumes,
            config=self.config,
            real_mask=_real_mask,
        ):
            reason = "goal_reached"
        else:
            stage_fractions = _stage_fractions(
                int(continuation_steps),
                power=float(max(self.config.continuation_fraction_power, 1.0)),
            )
            _stall_patience = int(getattr(self.config, "stall_patience", 0) or 0)
            _stall_rtol = float(getattr(self.config, "stall_rtol", 1e-05))
            _stall_stages_max = max(1, int(getattr(self.config, "stall_stages", 2)))
            _stalled_stages = 0
            for stage_index, stage_fraction in enumerate(stage_fractions, start=1):
                _stage_stall = 0
                _stage_iterations = 0
                _evals_at_stage_start = self._eval_count
                stage_target = _interpolate_stage_target(
                    base=base_volumes,
                    target=target,
                    fraction=stage_fraction,
                    mode=str(getattr(self.config, "continuation_mode", "linear")),
                )
                for iteration in range(int(self.config.max_stage_iter)):
                    if (
                        max_stage_evals > 0
                        and self._eval_count - _evals_at_stage_start > max_stage_evals
                    ):
                        stage_eval_budget_hits += 1
                        stage_break_reasons[stage_index] = "eval_budget"
                        self.logger.warning(
                            "stage %d: evaluation budget spent (%d > %d) before the stage target was met -- advancing the continuation",
                            stage_index,
                            self._eval_count - _evals_at_stage_start,
                            max_stage_evals,
                        )
                        break
                    metrics_before = _volume_metrics(
                        stage_target, current_snapshot.volumes
                    )
                    if _is_converged(
                        target=stage_target,
                        actual=current_snapshot.volumes,
                        config=self.config,
                        real_mask=_real_mask,
                    ):
                        break
                    _stage_iterations += 1
                    jacobian = _build_weight_jacobian(
                        cells=current_cells,
                        points=points_arr,
                        count=n_total,
                        min_internal_face_area=float(
                            self.config.min_internal_face_area
                        ),
                        active_mask=active_mask,
                    )
                    residual = stage_target - current_snapshot.volumes
                    if soft_pins:
                        from laguerre_core.alexandrov._active_constraints import (
                            apply_soft_pin_penalty,
                        )

                        jacobian, residual = apply_soft_pin_penalty(
                            jacobian=jacobian,
                            residual=residual,
                            weights=weights,
                            soft_pins=soft_pins,
                        )
                    _schwarz_precond = None
                    if str(self.config.linear_solver) == "schwarz_cg":
                        try:
                            from laguerre_core.alexandrov._schwarz import (
                                build_clusters_from_jacobian as _build_clusters_j,
                            )
                            from laguerre_core.alexandrov._schwarz import (
                                build_schwarz_preconditioner as _build_schwarz_precond,
                            )

                            _is_r = (
                                is_real
                                if is_real is not None
                                else np.ones(n_total, dtype=bool)
                            )
                            _schwarz_clusters, _ = _build_clusters_j(
                                jacobian=jacobian, is_real=_is_r
                            )
                            _n_active = int(len(active_indices))
                            _j_active = jacobian[np.ix_(active_indices, active_indices)]
                            _j_system = _j_active[:-1, :-1] + float(
                                self.config.damping_min
                            ) * eye(_n_active - 1, format="csc")
                            _schwarz_precond = _build_schwarz_precond(
                                system=_j_system,
                                clusters=_schwarz_clusters,
                                active_indices=active_indices,
                                damping=0.0,
                                n_jobs=-1,
                            )
                        except (ValueError, np.linalg.LinAlgError):
                            _schwarz_precond = None
                    accepted = None
                    damping_trial = damping
                    for _ in range(int(self.config.max_damping_trials)):
                        _budget_left = None
                        if max_stage_evals > 0:
                            _budget_left = max_stage_evals - (
                                self._eval_count - _evals_at_stage_start
                            )
                            if _budget_left <= 0:
                                stage_eval_budget_hits += 1
                                stage_break_reasons[stage_index] = "eval_budget"
                                self.logger.warning(
                                    "stage %d: evaluation budget spent (%d > %d) inside the damping loop -- advancing the continuation",
                                    stage_index,
                                    self._eval_count - _evals_at_stage_start,
                                    max_stage_evals,
                                )
                                break
                            _budget_left = max(
                                _budget_left, int(self.config.max_line_search_steps)
                            )
                        _is_newton_stage = bool(
                            stage_index >= int(getattr(self.config, "picard_stages", 0))
                        )
                        _use_fortified = (
                            _is_newton_stage
                            and bool(getattr(self.config, "pure_newton", False))
                            and (float(getattr(self.config, "log_barrier_mu", 0.0)) > 0)
                        )
                        if _use_fortified:
                            from laguerre_core.alexandrov._fortified_step import (
                                solve_fortified_step,
                            )

                            _damping_mode = str(
                                getattr(self.config, "damping_mode", "uniform")
                            )
                            delta, predicted_reduction, _ = solve_fortified_step(
                                jacobian=jacobian,
                                residual=residual,
                                damping=damping_trial,
                                active_indices=active_indices,
                                current_volumes=current_snapshot.volumes,
                                target_volumes=target,
                                linear_solver=str(self.config.linear_solver),
                                log_barrier_mu=float(
                                    getattr(self.config, "log_barrier_mu", 0.0)
                                ),
                                per_volume_damping=_damping_mode == "per_volume",
                                empty_cell_diag_reg=float(
                                    getattr(self.config, "empty_cell_diag_reg", 0.0)
                                ),
                                empty_cell_diag_frac=float(
                                    getattr(self.config, "empty_cell_diag_frac", 1e-06)
                                ),
                            )
                        else:
                            delta, predicted_reduction = _solve_weight_step(
                                jacobian=jacobian,
                                residual=residual,
                                damping=damping_trial,
                                active_indices=active_indices,
                                linear_solver=str(self.config.linear_solver),
                                target_volumes=target,
                                damping_mode=str(
                                    getattr(self.config, "damping_mode", "uniform")
                                ),
                                schwarz_preconditioner=_schwarz_precond,
                                empty_cell_diag_reg=float(
                                    getattr(self.config, "empty_cell_diag_reg", 0.0)
                                ),
                                empty_cell_diag_frac=float(
                                    getattr(self.config, "empty_cell_diag_frac", 1e-06)
                                ),
                            )
                        if predicted_reduction <= 0.0:
                            accepted = {
                                "accepted": False,
                                "success": False,
                                "reason": "zero_predicted_reduction",
                            }
                            break
                        _ramp_val = progressive_gate_ramp(
                            stage_fraction=float(stage_fraction),
                            ramp_start=float(
                                getattr(self.config, "progressive_ls_ramp_start", 0.0)
                            ),
                            ramp_end=float(
                                getattr(self.config, "progressive_ls_ramp_end", 0.25)
                            ),
                        )
                        _mode = (
                            "per_particle"
                            if _ramp_val >= 0.5
                            else str(self.config.trust_radius_mode)
                        )
                        delta, step_hit_boundary = _apply_trust_radius(
                            delta=delta,
                            trust_radius=trust_radius,
                            trust_radius_mode=_mode,
                            target_volumes=target,
                            weights=weights,
                            active_indices=active_indices,
                        )
                        accepted = self._line_search(
                            max_trials=_budget_left,
                            points=points_arr,
                            weights=weights,
                            delta=delta,
                            stage_target=stage_target,
                            current_objective=float(metrics_before["objective"]),
                            current_snapshot=current_snapshot,
                            domain_spec=domain_spec,
                            predicted_reduction=predicted_reduction,
                            current_residual=residual,
                            is_real=is_real,
                            stage_fraction=stage_fraction,
                            frozen_overrides=frozen_overrides,
                            frozen_offsets=frozen_offsets,
                            soft_pins=soft_pins,
                        )
                        for _h in accepted.get("ls_history") or ():
                            _r = str(_h.get("rejection", ""))
                            for _g in gate_rejections:
                                if _r.startswith(_g):
                                    gate_rejections[_g] += 1
                        if accepted["accepted"]:
                            accepted["damping"] = float(damping_trial)
                            damping = max(
                                residual_damping_floor(self.config, residual, target),
                                damping_trial * float(self.config.damping_shrink),
                            )
                            rho = float(accepted.get("rho", 1.0))
                            if (
                                rho > float(self.config.trust_rho_expand)
                                and step_hit_boundary
                            ):
                                trust_radius = min(
                                    trust_radius * 2.0,
                                    float(self.config.trust_radius_max),
                                )
                            elif rho < float(self.config.trust_rho_shrink):
                                trust_radius = max(
                                    trust_radius * 0.5,
                                    float(self.config.trust_radius_min),
                                )
                            break
                        damping_trial = min(
                            float(self.config.damping_max),
                            damping_trial * float(self.config.damping_growth),
                        )
                    if accepted is None or not accepted["accepted"]:
                        reports.append(
                            AlexandrovIterationReport(
                                stage=stage_index,
                                stage_fraction=stage_fraction,
                                iteration=iteration,
                                objective_before=float(metrics_before["objective"]),
                                objective_after=float(metrics_before["objective"]),
                                rms_rel_error_before=float(
                                    metrics_before["rms_rel_error"]
                                ),
                                rms_rel_error_after=float(
                                    metrics_before["rms_rel_error"]
                                ),
                                max_abs_rel_error_before=float(
                                    metrics_before["max_abs_rel_error"]
                                ),
                                max_abs_rel_error_after=float(
                                    metrics_before["max_abs_rel_error"]
                                ),
                                damping=float(damping_trial),
                                accepted_scale=0.0,
                                step_norm=0.0,
                                missing_cell_count_before=int(
                                    len(current_snapshot.missing_cell_ids)
                                ),
                                missing_cell_count_after=int(
                                    len(current_snapshot.missing_cell_ids)
                                ),
                                internal_face_count=int(
                                    current_snapshot.internal_face_count
                                ),
                                accepted=False,
                                reason=str(accepted.get("reason", "line_search_failed"))
                                if accepted is not None
                                else "line_search_failed",
                            )
                        )
                        line_search_failure_reason = (
                            str(accepted.get("reason", "line_search_failed"))
                            if accepted is not None
                            else "line_search_failed"
                        )
                        reason = "line_search_failed"
                        if any((rep.accepted for rep in reports)):
                            stage_break_reasons.setdefault(
                                stage_index,
                                f"line_search_failed:{line_search_failure_reason}",
                            )
                            self.logger.warning(
                                "stage %d: no improving step (%s) -- skipping the stage",
                                stage_index,
                                line_search_failure_reason,
                            )
                            break
                        _stage_stats.append(
                            {
                                "stage": int(stage_index),
                                "iters": int(_stage_iterations),
                                "evals": int(self._eval_count - _evals_at_stage_start),
                                "rms_stage": float(
                                    _volume_metrics(
                                        stage_target, current_snapshot.volumes
                                    )["rms_rel_error"]
                                ),
                                "break": str(stage_break_reasons.get(stage_index, "")),
                            }
                        )
                        return self._build_result(
                            status="not_solved",
                            reason=reason,
                            points=points_arr,
                            target_volumes=target,
                            initial_weights=initial_weights_used,
                            final_weights=weights,
                            initial_snapshot=initial_snapshot,
                            final_snapshot=current_snapshot,
                            iterations=reports,
                            metadata=self.config.to_dict()
                            | {
                                "backend": getattr(
                                    self.tessellation_fn,
                                    "__name__",
                                    str(self.tessellation_fn),
                                ),
                                "line_search_failure_reason": str(
                                    line_search_failure_reason
                                ),
                                "line_search_gate_rejections": dict(gate_rejections),
                                "n_evals": int(self._eval_count),
                                "max_stage_evals": int(max_stage_evals),
                                "stage_eval_budget_hits": int(stage_eval_budget_hits),
                                "stage_break_reasons": {
                                    str(k): v for k, v in stage_break_reasons.items()
                                },
                                "stage_stats": list(_stage_stats),
                            },
                        )
                    next_weights = accepted["weights"]
                    next_cells = accepted["cells"]
                    next_snapshot = accepted["snapshot"]
                    metrics_after = _volume_metrics(stage_target, next_snapshot.volumes)
                    if _stall_patience > 0:
                        _rms_before_iter = float(metrics_before["rms_rel_error"])
                        _rms_after_iter = float(metrics_after["rms_rel_error"])
                        _stage_stall = (
                            _stage_stall + 1
                            if _rms_before_iter - _rms_after_iter
                            <= _stall_rtol * _rms_before_iter
                            else 0
                        )
                    reports.append(
                        AlexandrovIterationReport(
                            stage=stage_index,
                            stage_fraction=stage_fraction,
                            iteration=iteration,
                            objective_before=float(metrics_before["objective"]),
                            objective_after=float(metrics_after["objective"]),
                            rms_rel_error_before=float(metrics_before["rms_rel_error"]),
                            rms_rel_error_after=float(metrics_after["rms_rel_error"]),
                            max_abs_rel_error_before=float(
                                metrics_before["max_abs_rel_error"]
                            ),
                            max_abs_rel_error_after=float(
                                metrics_after["max_abs_rel_error"]
                            ),
                            damping=float(accepted["damping"]),
                            accepted_scale=float(accepted["scale"]),
                            step_norm=float(np.linalg.norm(next_weights - weights)),
                            missing_cell_count_before=int(
                                len(current_snapshot.missing_cell_ids)
                            ),
                            missing_cell_count_after=int(
                                len(next_snapshot.missing_cell_ids)
                            ),
                            internal_face_count=int(next_snapshot.internal_face_count),
                            reason=str(accepted.get("reason", "accepted")),
                            rho=float(accepted.get("rho", 1.0)),
                            predicted_reduction=float(
                                accepted.get("predicted_reduction", 0.0)
                            ),
                            trust_radius=float(trust_radius),
                            linear_solver_used=str(self.config.linear_solver),
                        )
                    )
                    weights = next_weights
                    current_cells = next_cells
                    current_snapshot = next_snapshot
                    if (
                        max_stage_evals > 0
                        and self._eval_count - _evals_at_stage_start > max_stage_evals
                    ):
                        stage_eval_budget_hits += 1
                        stage_break_reasons[stage_index] = "eval_budget"
                        self.logger.warning(
                            "stage %d: %d evaluations spent (> budget %d) with the stage target still unmet -- advancing the continuation instead of grinding",
                            stage_index,
                            self._eval_count - _evals_at_stage_start,
                            max_stage_evals,
                        )
                        break
                _stage_evals = self._eval_count - _evals_at_stage_start
                _stage_rms = float(
                    _volume_metrics(stage_target, current_snapshot.volumes)[
                        "rms_rel_error"
                    ]
                )
                _stage_stats.append(
                    {
                        "stage": int(stage_index),
                        "iters": int(_stage_iterations),
                        "evals": int(_stage_evals),
                        "rms_stage": float(_stage_rms),
                        "break": str(stage_break_reasons.get(stage_index, "")),
                    }
                )
                self.logger.info(
                    "stage %d/%d done: iters=%d evals=%d rms_stage=%.3e %s",
                    stage_index,
                    len(stage_fractions),
                    _stage_iterations,
                    _stage_evals,
                    _stage_rms,
                    f"[budget {max_stage_evals} spent]"
                    if stage_break_reasons.get(stage_index) == "eval_budget"
                    else "",
                )
                if _is_converged(
                    target=target,
                    actual=current_snapshot.volumes,
                    config=self.config,
                    real_mask=_real_mask,
                ):
                    reason = "goal_reached"
                    break
                if _stall_patience > 0 and _stage_stall >= _stall_patience:
                    _stalled_stages += 1
                    stage_break_reasons[stage_index] = "stalled"
                    self.logger.warning(
                        "stage %d: stalled (%d consecutive iterations moved the stage rms by < %g relative) -- abandoning the stage",
                        stage_index,
                        _stage_stall,
                        _stall_rtol,
                    )
                    if _stalled_stages >= _stall_stages_max:
                        reason = "stalled"
                        _stall_rms = float(
                            _volume_metrics(target, current_snapshot.volumes)[
                                "rms_rel_error"
                            ]
                        )
                        self.logger.warning(
                            "stalled for %d consecutive stages -- stopping the continuation at rms=%.3e: the residual is not reducible by the weights, so look for cells that cannot hold their target volume",
                            _stalled_stages,
                            _stall_rms,
                        )
                        break
                else:
                    _stalled_stages = 0
                _ee_rms_rel = float(getattr(self.config, "early_exit_rms_rel", 0.0))
                if _ee_rms_rel > 0.0:
                    _ee_metrics = _volume_metrics(target, current_snapshot.volumes)
                    _ee_rms = float(_ee_metrics.get("rms_rel_error", 1.0))
                    _ee_missing = int(len(current_snapshot.missing_cell_ids))
                    if _ee_rms < _ee_rms_rel and _ee_missing == 0:
                        reason = "coarse_converged"
                        self.logger.info(
                            "early-exit stage %d: rms=%.4f < %.4f, missing=%d",
                            stage_index,
                            _ee_rms,
                            _ee_rms_rel,
                            _ee_missing,
                        )
                        break
            if reason != "goal_reached" and _is_converged(
                target=target,
                actual=current_snapshot.volumes,
                config=self.config,
                real_mask=_real_mask,
            ):
                reason = "goal_reached"
        status = "solved" if reason == "goal_reached" else "not_solved"
        return self._build_result(
            status=status,
            reason=reason,
            points=points_arr,
            target_volumes=target,
            initial_weights=initial_weights_used,
            final_weights=weights,
            initial_snapshot=initial_snapshot,
            final_snapshot=current_snapshot,
            iterations=reports,
            metadata=self.config.to_dict()
            | {
                "backend": getattr(
                    self.tessellation_fn, "__name__", str(self.tessellation_fn)
                ),
                "line_search_gate_rejections": dict(gate_rejections),
                "n_evals": int(self._eval_count),
                "max_stage_evals": int(max_stage_evals),
                "stage_eval_budget_hits": int(stage_eval_budget_hits),
                "stage_break_reasons": {
                    str(k): v for k, v in stage_break_reasons.items()
                },
                "stage_stats": list(_stage_stats),
            },
        )

    def _counting_tessellation_fn(self):
        inner = self.tessellation_fn

        def counted(*, points, weights, domain_spec, logger=None):
            self._eval_count += 1
            return inner(
                points=points, weights=weights, domain_spec=domain_spec, logger=logger
            )

        return counted

    def _run_cells(
        self,
        *,
        points: np.ndarray,
        weights: np.ndarray,
        domain_spec: Mapping[str, object],
    ) -> Sequence[object]:
        return self._counted_tessellation(
            points=points,
            weights=weights,
            domain_spec=dict(domain_spec),
            logger=self.logger,
        )

    def _line_search(
        self,
        *,
        max_trials: int | None = None,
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
    ) -> dict[str, Any]:
        return run_alexandrov_line_search(
            max_trials=max_trials,
            config=self.config,
            tessellation_fn=self._counted_tessellation,
            logger=self.logger,
            points=points,
            weights=weights,
            delta=delta,
            stage_target=stage_target,
            current_objective=current_objective,
            current_snapshot=current_snapshot,
            domain_spec=domain_spec,
            predicted_reduction=predicted_reduction,
            current_residual=current_residual,
            soft_pins=soft_pins,
            is_real=is_real,
            stage_fraction=stage_fraction,
            frozen_overrides=frozen_overrides,
            frozen_offsets=frozen_offsets,
        )

    def _build_result(
        self,
        *,
        status: str,
        reason: str,
        points: np.ndarray,
        target_volumes: np.ndarray,
        initial_weights: np.ndarray,
        final_weights: np.ndarray,
        initial_snapshot: AlexandrovSnapshot,
        final_snapshot: AlexandrovSnapshot,
        iterations: list[AlexandrovIterationReport],
        metadata: dict[str, Any],
    ) -> AlexandrovWeightSolveResult:
        return AlexandrovWeightSolveResult(
            status=status,
            reason=reason,
            points=points,
            target_volumes=np.asarray(target_volumes, dtype=float).copy(),
            initial_weights=np.asarray(initial_weights, dtype=float).copy(),
            final_weights=np.asarray(final_weights, dtype=float).copy(),
            initial_snapshot=initial_snapshot,
            final_snapshot=final_snapshot,
            iterations=list(iterations),
            metadata=dict(metadata),
        )
