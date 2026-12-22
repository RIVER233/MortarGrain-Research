from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
import numpy as np

__all__ = ["VolumeSolveResult", "VolumeSolveSpec"]


@dataclass(frozen=True)
class VolumeSolveSpec:
    volumes: np.ndarray
    diameters: np.ndarray
    morph_targets: Mapping[str, Any]
    json_cfg: Mapping[str, Any]
    n_real: int
    domain_mm: float
    packing: float
    seed: int = 42
    base_fill_cap: int = 0
    no_bw: bool = False
    dd_grid: tuple[int, int, int] = (3, 1, 1)
    dd_partition_mode: str = "auto"
    tag: str = "stage3"
    volume_solver: str = "alexandrov"
    sinkhorn_backend: str = "auto"
    sinkhorn_epsilon: float | None = None
    sinkhorn_polish_steps: int = 5
    sinkhorn_anneal_levels: int = 12
    sinkhorn_target_samples: int = 200000

    @property
    def domain_volume(self) -> float:
        return float(self.domain_mm) ** 3

    @property
    def domain_spec(self) -> dict[str, Any]:
        d = float(self.domain_mm)
        return {
            "type": "box",
            "limits": np.array([[0, d], [0, d], [0, d]], dtype=float),
        }


@dataclass(frozen=True)
class VolumeSolveResult:
    points: np.ndarray
    weights: np.ndarray
    target_volumes: np.ndarray
    is_real: np.ndarray
    dd_section: str = "global"
    dd_cfg: Any = None
    clump_map: dict[int, int] = field(default_factory=dict)
    axial_pockets: dict[str, Any] = field(default_factory=dict)
    volume_topology_summary: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0

    @property
    def n_total(self) -> int:
        return int(len(self.points))
