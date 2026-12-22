from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import numpy as np

EPS = 1e-12
MORPH_METRIC_KEYS = (
    "sphericity",
    "elongation",
    "flatness",
    "face_distance_cv",
    "neighbor_anisotropy",
)
DEFAULT_METRIC_WEIGHTS = {
    "sphericity": 0.4,
    "elongation": 1.0,
    "flatness": 1.0,
    "face_distance_cv": 0.0,
    "neighbor_anisotropy": 0.0,
}


class FeasibilityStatus(str, Enum):
    FEASIBLE = "feasible"
    TRANSFORM_NEEDED = "transform_needed"
    IMPOSSIBLE_NOW = "impossible_now"


@dataclass(frozen=True)
class TargetSet:
    volumes: np.ndarray
    diameters: np.ndarray | None = None
    grades: np.ndarray | None = None
    pockets: np.ndarray | None = None

    @classmethod
    def from_sequences(
        cls,
        *,
        volumes: Sequence[float],
        diameters: Sequence[float] | None = None,
        grades: Sequence[str] | None = None,
        pockets: Sequence[int] | None = None,
    ) -> TargetSet:
        v = np.asarray(volumes, dtype=float)
        if v.ndim != 1:
            raise ValueError("target volumes must be a 1D array")
        d = None if diameters is None else np.asarray(diameters, dtype=float)
        g = None if grades is None else np.asarray(grades, dtype=object)
        p = None if pockets is None else np.asarray(pockets, dtype=int)
        for name, arr in (("diameters", d), ("grades", g), ("pockets", p)):
            if arr is not None and len(arr) != len(v):
                raise ValueError(f"target {name} length mismatch")
        return cls(volumes=v, diameters=d, grades=g, pockets=p)

    def to_dict(self) -> dict[str, Any]:
        return {
            "volumes": [float(v) for v in self.volumes],
            "diameters": None
            if self.diameters is None
            else [float(v) for v in self.diameters],
            "grades": None if self.grades is None else [str(v) for v in self.grades],
            "pockets": None if self.pockets is None else [int(v) for v in self.pockets],
        }


@dataclass(frozen=True)
class CandidateSet:
    volumes: np.ndarray
    pockets: np.ndarray | None = None
    topology_pass: np.ndarray | None = None
    survival_score: np.ndarray | None = None

    @classmethod
    def from_sequences(
        cls,
        *,
        volumes: Sequence[float],
        pockets: Sequence[int] | None = None,
        topology_pass: Sequence[bool] | None = None,
        survival_score: Sequence[float] | None = None,
    ) -> CandidateSet:
        v = np.asarray(volumes, dtype=float)
        if v.ndim != 1:
            raise ValueError("candidate volumes must be a 1D array")
        p = None if pockets is None else np.asarray(pockets, dtype=int)
        t = None if topology_pass is None else np.asarray(topology_pass, dtype=bool)
        s = None if survival_score is None else np.asarray(survival_score, dtype=float)
        for name, arr in (("pockets", p), ("topology_pass", t), ("survival_score", s)):
            if arr is not None and len(arr) != len(v):
                raise ValueError(f"candidate {name} length mismatch")
        return cls(volumes=v, pockets=p, topology_pass=t, survival_score=s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "volumes": [float(v) for v in self.volumes],
            "pockets": None if self.pockets is None else [int(v) for v in self.pockets],
            "topology_pass": None
            if self.topology_pass is None
            else [bool(v) for v in self.topology_pass],
            "survival_score": None
            if self.survival_score is None
            else [float(v) for v in self.survival_score],
        }


@dataclass(frozen=True)
class BudgetReport:
    target_total: float
    domain_volume: float | None
    target_domain_fraction: float | None
    total_budget_pass: bool | None
    grade_totals: dict[str, float] = field(default_factory=dict)
    pocket_target_totals: dict[int, float] = field(default_factory=dict)
    pocket_candidate_totals: dict[int, float] = field(default_factory=dict)
    pocket_budget_pass: dict[int, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_total": float(self.target_total),
            "domain_volume": None
            if self.domain_volume is None
            else float(self.domain_volume),
            "target_domain_fraction": None
            if self.target_domain_fraction is None
            else float(self.target_domain_fraction),
            "total_budget_pass": self.total_budget_pass,
            "grade_totals": {str(k): float(v) for k, v in self.grade_totals.items()},
            "pocket_target_totals": {
                str(k): float(v) for k, v in self.pocket_target_totals.items()
            },
            "pocket_candidate_totals": {
                str(k): float(v) for k, v in self.pocket_candidate_totals.items()
            },
            "pocket_budget_pass": {
                str(k): bool(v) for k, v in self.pocket_budget_pass.items()
            },
        }


@dataclass(frozen=True)
class FeasibleGraph:
    edges: np.ndarray
    max_rel_err: float
    same_pocket_only: bool
    min_survival_score: float | None = None

    @property
    def feasible_edge_count(self) -> int:
        return int(np.sum(np.asarray(self.edges, dtype=bool)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": [int(v) for v in self.edges.shape],
            "feasible_edge_count": self.feasible_edge_count,
            "max_rel_err": float(self.max_rel_err),
            "same_pocket_only": bool(self.same_pocket_only),
            "min_survival_score": None
            if self.min_survival_score is None
            else float(self.min_survival_score),
        }


@dataclass(frozen=True)
class TargetRejectReport:
    target_index: int
    reason: str
    feasible_edge_count: int
    candidate_indices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_index": int(self.target_index),
            "reason": str(self.reason),
            "feasible_edge_count": int(self.feasible_edge_count),
            "candidate_indices": [int(v) for v in self.candidate_indices],
        }


@dataclass(frozen=True)
class HallDeficitReport:
    target_indices: list[int]
    candidate_indices: list[int]
    deficit_count: int
    deficit_target_volume: float
    diagnostic_type: str = "exact"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_indices": [int(v) for v in self.target_indices],
            "candidate_indices": [int(v) for v in self.candidate_indices],
            "deficit_count": int(self.deficit_count),
            "deficit_target_volume": float(self.deficit_target_volume),
            "diagnostic_type": str(self.diagnostic_type),
        }


@dataclass(frozen=True)
class PocketFeasibilityReport:
    pocket_index: int
    target_count: int
    candidate_count: int
    matched_count: int
    target_volume: float
    candidate_volume: float
    matched_target_volume: float
    unmatched_target_volume: float
    budget_deficit: float
    max_coverage: float
    feasible_edge_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pocket_index": int(self.pocket_index),
            "target_count": int(self.target_count),
            "candidate_count": int(self.candidate_count),
            "matched_count": int(self.matched_count),
            "target_volume": float(self.target_volume),
            "candidate_volume": float(self.candidate_volume),
            "matched_target_volume": float(self.matched_target_volume),
            "unmatched_target_volume": float(self.unmatched_target_volume),
            "budget_deficit": float(self.budget_deficit),
            "max_coverage": float(self.max_coverage),
            "feasible_edge_count": int(self.feasible_edge_count),
        }


@dataclass(frozen=True)
class MatchingSolveResult:
    target_count: int
    candidate_count: int
    feasible_edge_count: int
    matched_count: int
    matched_target_volume: float
    total_target_volume: float
    max_coverage: float
    unmatched_target_count: int
    unmatched_target_volume: float
    matches: list[dict[str, Any]]
    pocket_summary: dict[int, dict[str, float]]
    reject_reason_by_target: dict[int, str] = field(default_factory=dict)
    target_reject_reports: list[TargetRejectReport] = field(default_factory=list)
    hall_deficits: list[HallDeficitReport] = field(default_factory=list)
    pocket_reports: list[PocketFeasibilityReport] = field(default_factory=list)
    pocket_deficit: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_count": int(self.target_count),
            "candidate_count": int(self.candidate_count),
            "feasible_edge_count": int(self.feasible_edge_count),
            "matched_count": int(self.matched_count),
            "matched_target_volume": float(self.matched_target_volume),
            "total_target_volume": float(self.total_target_volume),
            "max_coverage": float(self.max_coverage),
            "unmatched_target_count": int(self.unmatched_target_count),
            "unmatched_target_volume": float(self.unmatched_target_volume),
            "matches": [dict(row) for row in self.matches],
            "pocket_summary": {
                str(k): {str(kk): float(vv) for kk, vv in val.items()}
                for k, val in self.pocket_summary.items()
            },
            "reject_reason_by_target": {
                str(k): str(v) for k, v in self.reject_reason_by_target.items()
            },
            "target_reject_reports": [
                row.to_dict() for row in self.target_reject_reports
            ],
            "hall_deficits": [row.to_dict() for row in self.hall_deficits],
            "pocket_reports": [row.to_dict() for row in self.pocket_reports],
            "pocket_deficit": {
                str(k): float(v) for k, v in self.pocket_deficit.items()
            },
        }


@dataclass(frozen=True)
class LinearFeasibilityReport:
    variable_count: int
    equation_count: int
    rank: int
    residual_norm: float
    target_norm: float
    relative_residual: float
    feasible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable_count": int(self.variable_count),
            "equation_count": int(self.equation_count),
            "rank": int(self.rank),
            "residual_norm": float(self.residual_norm),
            "target_norm": float(self.target_norm),
            "relative_residual": float(self.relative_residual),
            "feasible": bool(self.feasible),
        }


@dataclass(frozen=True)
class FeasibilityReport:
    status: FeasibilityStatus
    reasons: list[str]
    budget: BudgetReport
    graph: FeasibleGraph | None = None
    matching: MatchingSolveResult | None = None
    linear: LinearFeasibilityReport | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "reasons": [str(v) for v in self.reasons],
            "budget": self.budget.to_dict(),
            "graph": None if self.graph is None else self.graph.to_dict(),
            "matching": None if self.matching is None else self.matching.to_dict(),
            "linear": None if self.linear is None else self.linear.to_dict(),
            "metadata": dict(self.metadata),
        }


def sum_by_pocket(volumes: np.ndarray, pockets: np.ndarray | None) -> dict[int, float]:
    if pockets is None:
        return {}
    values = np.asarray(volumes, dtype=float)
    pocket_arr = np.asarray(pockets, dtype=int)
    out: dict[int, float] = {}
    for pocket in np.unique(pocket_arr):
        mask = pocket_arr == pocket
        out[int(pocket)] = float(np.sum(values[mask]))
    return out
