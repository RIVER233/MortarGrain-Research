from __future__ import annotations
import numpy as np

COATING_BUDGET_NOTE = "V_coated = V_bare + t*·A_bare (obstruction/room volume only); delivered aggregate volume = V_bare; t* = paste-film thickness budget from the flat film field (same number as the fine-phase room floor)"


def aggregate_area(d_eq_mm, sphericity) -> np.ndarray:
    d = np.asarray(d_eq_mm, dtype=float)
    psi = np.asarray(sphericity, dtype=float)
    if np.any(d <= 0.0):
        raise ValueError("aggregate_area: d_eq must be positive")
    if np.any(psi <= 0.0):
        raise ValueError("aggregate_area: sphericity must be positive")
    return np.pi * d * d / psi


def coated_volumes(*, bare_volumes_mm3, areas_mm2, film_mm) -> np.ndarray:
    v = np.asarray(bare_volumes_mm3, dtype=float)
    a = np.asarray(areas_mm2, dtype=float)
    if v.shape != a.shape:
        raise ValueError(f"coated_volumes: V {v.shape} and A {a.shape} shapes differ")
    t = np.asarray(film_mm, dtype=float)
    if t.ndim == 0:
        t = np.full(v.shape, float(t))
    elif t.shape != v.shape:
        raise ValueError(
            f"coated_volumes: film {t.shape} and V/A {v.shape} shapes differ"
        )
    if np.any(v <= 0.0):
        raise ValueError("coated_volumes: bare aggregate volume must be positive")
    if np.any(a < 0.0):
        raise ValueError("coated_volumes: surface area cannot be negative")
    if np.any(t < 0.0):
        raise ValueError("coated_volumes: film thickness cannot be negative")
    return v + t * a
