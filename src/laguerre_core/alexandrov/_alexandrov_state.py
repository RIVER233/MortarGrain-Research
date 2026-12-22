from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from laguerre_core.alexandrov._diagnostics import _volume_metrics

__all__ = [
    "AlexandrovIterationReport",
    "AlexandrovSnapshot",
    "AlexandrovWeightSolveResult",
]


@dataclass(frozen=True)
class AlexandrovSnapshot:
    volumes: np.ndarray
    missing_cell_ids: list[int]
    internal_face_count: int
    backend_cell_count: int

    @property
    def present_cell_ratio(self) -> float:
        n = int(len(self.volumes))
        return float(self.backend_cell_count) / max(n, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_count": int(len(self.volumes)),
            "backend_cell_count": int(self.backend_cell_count),
            "present_cell_ratio": self.present_cell_ratio,
            "volume_total": float(np.sum(self.volumes)),
            "volume_min": float(np.min(self.volumes)) if len(self.volumes) else 0.0,
            "volume_max": float(np.max(self.volumes)) if len(self.volumes) else 0.0,
            "missing_cell_count": int(len(self.missing_cell_ids)),
            "missing_cell_ids": [int(v) for v in self.missing_cell_ids[:64]],
            "internal_face_count": int(self.internal_face_count),
        }


@dataclass(frozen=True)
class AlexandrovIterationReport:
    stage: int
    stage_fraction: float
    iteration: int
    objective_before: float
    objective_after: float
    rms_rel_error_before: float
    rms_rel_error_after: float
    max_abs_rel_error_before: float
    max_abs_rel_error_after: float
    damping: float
    accepted_scale: float
    step_norm: float
    missing_cell_count_before: int
    missing_cell_count_after: int
    internal_face_count: int
    accepted: bool = True
    reason: str = "accepted"
    rho: float = 1.0
    predicted_reduction: float = 0.0
    trust_radius: float = 0.0
    tessellation_ms: float = 0.0
    assembly_ms: float = 0.0
    linear_solve_ms: float = 0.0
    line_search_ms: float = 0.0
    line_search_attempts: int = 0
    linear_solver_used: str = ""
    jacobian_condition_estimate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": int(self.stage),
            "stage_fraction": float(self.stage_fraction),
            "iteration": int(self.iteration),
            "objective_before": float(self.objective_before),
            "objective_after": float(self.objective_after),
            "rms_rel_error_before": float(self.rms_rel_error_before),
            "rms_rel_error_after": float(self.rms_rel_error_after),
            "max_abs_rel_error_before": float(self.max_abs_rel_error_before),
            "max_abs_rel_error_after": float(self.max_abs_rel_error_after),
            "damping": float(self.damping),
            "accepted_scale": float(self.accepted_scale),
            "step_norm": float(self.step_norm),
            "missing_cell_count_before": int(self.missing_cell_count_before),
            "missing_cell_count_after": int(self.missing_cell_count_after),
            "internal_face_count": int(self.internal_face_count),
            "accepted": bool(self.accepted),
            "reason": str(self.reason),
            "rho": float(self.rho),
            "predicted_reduction": float(self.predicted_reduction),
            "trust_radius": float(self.trust_radius),
            "tessellation_ms": float(self.tessellation_ms),
            "assembly_ms": float(self.assembly_ms),
            "linear_solve_ms": float(self.linear_solve_ms),
            "line_search_ms": float(self.line_search_ms),
            "line_search_attempts": int(self.line_search_attempts),
            "linear_solver_used": str(self.linear_solver_used),
            "jacobian_condition_estimate": float(self.jacobian_condition_estimate),
        }


@dataclass(frozen=True)
class AlexandrovWeightSolveResult:
    status: str
    reason: str
    points: np.ndarray
    target_volumes: np.ndarray
    initial_weights: np.ndarray
    final_weights: np.ndarray
    initial_snapshot: AlexandrovSnapshot
    final_snapshot: AlexandrovSnapshot
    iterations: list[AlexandrovIterationReport] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        initial_metrics = _volume_metrics(
            self.target_volumes, self.initial_snapshot.volumes
        )
        final_metrics = _volume_metrics(
            self.target_volumes, self.final_snapshot.volumes
        )
        return {
            "status": str(self.status),
            "reason": str(self.reason),
            "points": self.points.tolist(),
            "target_volumes": [float(v) for v in self.target_volumes],
            "initial_weights": [float(v) for v in self.initial_weights],
            "final_weights": [float(v) for v in self.final_weights],
            "initial_snapshot": self.initial_snapshot.to_dict(),
            "final_snapshot": self.final_snapshot.to_dict(),
            "initial_metrics": dict(initial_metrics),
            "final_metrics": dict(final_metrics),
            "iterations": [row.to_dict() for row in self.iterations],
            "metadata": dict(self.metadata),
        }
