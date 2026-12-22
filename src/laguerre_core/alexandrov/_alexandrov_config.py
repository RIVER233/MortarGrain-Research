from __future__ import annotations
from dataclasses import dataclass
from typing import Any

__all__ = ["AlexandrovWeightSolveConfig"]


@dataclass(frozen=True)
class AlexandrovWeightSolveConfig:
    continuation_steps: int = 6
    continuation_fraction_power: float = 1.5
    max_stage_iter: int = 12
    rms_rel_tolerance: float = 0.0001
    max_abs_rel_tolerance: float = 0.0005
    absolute_volume_tolerance: float = 0.001
    max_rel_abs_floor_mm3: float = 0.0
    aggregate_rel_tolerance: float = 0.0
    damping_initial: float = 0.001
    damping_min: float = 1e-10
    damping_max: float = 10000.0
    damping_growth: float = 10.0
    damping_shrink: float = 0.5
    max_damping_trials: int = 8
    max_line_search_steps: int = 16
    line_search_shrink: float = 0.5
    min_internal_face_area: float = 1e-10
    target_sum_tolerance: float = 1e-08
    vanishing_cell_increase_limit: float = 0.5
    zero_volume_tolerance: float = 0.0
    zero_cell_increase_limit: float | None = None
    zero_cell_absolute_slack: int = 1
    missing_cell_absolute_slack: int = 0
    missing_cell_starved_ratio: float = 0.0
    max_weight_step_norm: float = 5000.0
    trust_radius_initial: float = 5000.0
    trust_radius_min: float = 1.0
    trust_radius_max: float = 50000.0
    trust_rho_accept: float = 0.1
    trust_rho_expand: float = 0.75
    trust_rho_shrink: float = 0.25
    trust_face_collapse_ratio: float = 0.5
    trust_radius_mode: str = "uniform"
    max_consecutive_rho_too_low: int = 4
    max_consecutive_flat_rejections: int = 6
    stall_patience: int = 0
    stall_rtol: float = 1e-05
    stall_stages: int = 2
    max_stage_evals: int = 0
    stage_eval_budget_ratio: float = 4.0
    linear_solver: str = "direct"
    bin_damping: dict | None = None
    spectral_diagnostics: bool = False
    damping_mode: str = "uniform"
    warm_start_enabled: bool = False
    warm_start_clip_lo: float = 0.05
    warm_start_clip_hi: float = 20.0
    adaptive_damping: bool = False
    adaptive_damping_kappa_threshold: float = 100.0
    adaptive_damping_boost_factor: float = 10.0
    picard_stages: int = 0
    picard_step_size: float = 1.0
    picard_direction_mode: str = "picard"
    picard_jacobi_clip: float = 4.6
    topology_band_guard: bool = False
    warmup_min_stages: int = 0
    conductance_clamp_mult: float = 0.0
    picard_exit_rms_schedule: list | None = None
    warmup_probe_enabled: bool = False
    warmup_probe_err_max: float = 5.0
    warmup_probe_damping_mult: float = 20.0
    newton_rescue_max_total: int = 6
    newton_stall_break: bool = False
    newton_stall_min_iters: int = 6
    newton_stall_streak: int = 4
    newton_stall_rel_gain: float = 0.005
    newton_max_stage_iter: int = 0
    rescue_no_progress_stage_break: bool = False
    warmup_reestimate_enabled: bool = False
    warmup_reestimate_revival_steps: int = 2
    pure_newton: bool = False
    log_barrier_mu: float = 0.0
    continuation_steps_auto: bool = False
    continuation_steps_policy: str = "fixed"
    continuation_steps_retry_fallback: bool = True
    early_exit_rms_rel: float = 0.0
    progressive_line_search: bool = True
    progressive_ls_ramp_start: float = 0.0
    progressive_ls_ramp_end: float = 0.25
    newton_damping_schedule: list | None = None
    continuation_mode: str = "linear"
    skip_j_prediction_gate: bool = False
    damping_floor_rel: float = 0.0
    damping_floor_abs_min: float = 1e-12
    empty_cell_diag_reg: float = 0.0
    empty_cell_diag_frac: float = 1e-06

    @classmethod
    def wide_span(cls, **overrides: Any) -> AlexandrovWeightSolveConfig:
        params: dict[str, Any] = {
            "continuation_steps": 12,
            "rms_rel_tolerance": 0.001,
            "max_stage_iter": 20,
            "max_damping_trials": 4,
            "max_line_search_steps": 10,
            "progressive_line_search": True,
            "vanishing_cell_increase_limit": 0.0,
            "trust_rho_accept": 0.005,
            "trust_rho_shrink": 0.25,
            "continuation_mode": "linear",
            "linear_solver": "auto",
        }
        params.update(overrides)
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "continuation_steps": int(self.continuation_steps),
            "continuation_fraction_power": float(self.continuation_fraction_power),
            "max_stage_iter": int(self.max_stage_iter),
            "max_stage_evals": int(self.max_stage_evals),
            "stage_eval_budget_ratio": float(self.stage_eval_budget_ratio),
            "rms_rel_tolerance": float(self.rms_rel_tolerance),
            "max_abs_rel_tolerance": float(self.max_abs_rel_tolerance),
            "absolute_volume_tolerance": float(self.absolute_volume_tolerance),
            "max_rel_abs_floor_mm3": float(self.max_rel_abs_floor_mm3),
            "aggregate_rel_tolerance": float(self.aggregate_rel_tolerance),
            "damping_initial": float(self.damping_initial),
            "damping_min": float(self.damping_min),
            "damping_max": float(self.damping_max),
            "damping_growth": float(self.damping_growth),
            "damping_shrink": float(self.damping_shrink),
            "max_damping_trials": int(self.max_damping_trials),
            "max_line_search_steps": int(self.max_line_search_steps),
            "line_search_shrink": float(self.line_search_shrink),
            "min_internal_face_area": float(self.min_internal_face_area),
            "target_sum_tolerance": float(self.target_sum_tolerance),
            "vanishing_cell_increase_limit": float(self.vanishing_cell_increase_limit),
            "zero_volume_tolerance": float(self.zero_volume_tolerance),
            "zero_cell_increase_limit": None
            if self.zero_cell_increase_limit is None
            else float(self.zero_cell_increase_limit),
            "max_weight_step_norm": float(self.max_weight_step_norm),
            "missing_cell_absolute_slack": int(self.missing_cell_absolute_slack),
            "missing_cell_starved_ratio": float(self.missing_cell_starved_ratio),
            "trust_radius_initial": float(self.trust_radius_initial),
            "trust_radius_mode": str(self.trust_radius_mode),
            "linear_solver": str(self.linear_solver),
            "continuation_steps_auto": bool(self.continuation_steps_auto),
            "continuation_steps_policy": str(self.continuation_steps_policy),
            "continuation_steps_retry_fallback": bool(
                self.continuation_steps_retry_fallback
            ),
            "early_exit_rms_rel": float(self.early_exit_rms_rel),
            "empty_cell_diag_reg": float(self.empty_cell_diag_reg),
            "empty_cell_diag_frac": float(self.empty_cell_diag_frac),
        }
