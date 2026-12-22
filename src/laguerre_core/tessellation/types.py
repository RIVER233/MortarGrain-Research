from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class VoronoiCell:
    id: int
    volume: float
    centroid: np.ndarray
    vertices: list[list[float]]
    faces: list[dict[str, object]]
