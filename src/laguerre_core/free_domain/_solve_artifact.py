from __future__ import annotations
import numpy as np

FLOOR_SOLVE_KEY = "target_floor"
FLOOR_BARE_KEY = "target_floor_bare"


def floor_bare_from_npz(z) -> np.ndarray:
    keys = z.files if hasattr(z, "files") else z.keys()
    key = FLOOR_BARE_KEY if FLOOR_BARE_KEY in keys else FLOOR_SOLVE_KEY
    return np.asarray(z[key], float)


def has_floor(z) -> bool:
    keys = z.files if hasattr(z, "files") else z.keys()
    return FLOOR_SOLVE_KEY in keys or FLOOR_BARE_KEY in keys


def floor_solve_from_npz(z) -> np.ndarray:
    return np.asarray(z[FLOOR_SOLVE_KEY], float)


def floor_keys(
    floor_solve: np.ndarray, floor_bare: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        FLOOR_SOLVE_KEY: np.asarray(floor_solve, float),
        FLOOR_BARE_KEY: np.asarray(floor_bare, float),
    }


def assert_floor_pair(
    floor_solve: np.ndarray,
    floor_bare: np.ndarray,
    fine_mask: np.ndarray,
    *,
    tol: float = 1e-09,
) -> None:
    fine = np.asarray(fine_mask, bool)
    fs = np.asarray(floor_solve, float)
    fb = np.asarray(floor_bare, float)
    if not fs.shape == fb.shape == fine.shape:
        raise SystemExit(
            f"Floor contract violated: floor_solve {fs.shape} / floor_bare {fb.shape} / fine_mask {fine.shape} shapes differ."
        )
    if not (np.isfinite(fs).all() and np.isfinite(fb).all()):
        raise SystemExit(
            "Floor contract violated: a floor array holds non-finite values."
        )
    low = fs[fine] < fb[fine] * (1.0 - tol) - 1e-12
    if low.any():
        i = int(np.flatnonzero(fine)[np.argmax(low)])
        raise SystemExit(
            f"Analytic-particle solve floor below bare material floor: {int(low.sum())} particles (first cell {i}: {fs[i]:.6f} < {fb[i]:.6f}) -- paste film/texture room did not enter the floor."
        )
    high = fs[~fine] > fb[~fine] * (1.0 + tol) + 1e-12
    if high.any():
        i = int(np.flatnonzero(~fine)[np.argmax(high)])
        raise SystemExit(
            f"Paste-cell solve floor above its map volume: {int(high.sum())} cells (first cell {i}: {fs[i]:.6f} > {fb[i]:.6f}) -- paste is claiming map volume first again."
        )
