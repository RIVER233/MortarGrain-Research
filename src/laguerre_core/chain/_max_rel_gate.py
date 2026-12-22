from __future__ import annotations
import numpy as np

REL_TOL = 0.001
ABS_FLOOR_MM3 = 0.001
AGG_REL_MAX = 0.0001
SIZE_BIN_EDGES_MM: tuple[float, ...] = (0.0, 0.3, 0.6, 1.18, 2.36, float("inf"))


def size_class(diameter_mm: float) -> str:
    d = float(diameter_mm)
    for lo, hi in zip(SIZE_BIN_EDGES_MM[:-1], SIZE_BIN_EDGES_MM[1:], strict=True):
        if lo <= d < hi:
            return f"[{lo:g},{hi:g})"
    return f"[{SIZE_BIN_EDGES_MM[0]:g},inf)"


def binding_deviation(
    target: np.ndarray,
    actual: np.ndarray,
    *,
    rel_tol: float,
    abs_floor: float,
    deficit_only: bool = False,
) -> np.ndarray:
    target = np.asarray(target, dtype=float)
    actual = np.asarray(actual, dtype=float)
    dev = np.abs(actual - target)
    num = target - actual if deficit_only else dev
    rel = num / np.maximum(target, 1e-300)
    return (rel > float(rel_tol)) & (dev > float(abs_floor))


def check(
    *,
    target: np.ndarray,
    actual: np.ndarray,
    diameters: np.ndarray,
    particle_ids: np.ndarray | None = None,
    is_virtual: np.ndarray | None = None,
    rel_tol: float = REL_TOL,
    abs_floor_mm3: float = ABS_FLOOR_MM3,
    agg_rel_max: float = AGG_REL_MAX,
) -> dict:
    target = np.asarray(target, dtype=float)
    actual = np.asarray(actual, dtype=float)
    diameters = np.asarray(diameters, dtype=float)
    virt = (
        np.zeros(len(target), bool)
        if is_virtual is None
        else np.asarray(is_virtual, bool)
    )
    if not len(target) == len(actual) == len(diameters) == len(virt):
        raise ValueError("target/actual/diameters/is_virtual must be row-aligned")
    ids = (
        np.full(len(target), -1, dtype=np.int64)
        if particle_ids is None
        else np.asarray(particle_ids, dtype=np.int64)
    )
    rel = np.abs(actual - target) / np.maximum(target, 1e-300)
    dev = np.abs(actual - target)
    over_old = rel > float(rel_tol)
    binding = (
        binding_deviation(target, actual, rel_tol=rel_tol, abs_floor=abs_floor_mm3)
        & ~virt
    )
    order = np.argsort(-rel)
    rows = [
        {
            "particle_id": int(ids[i]),
            "cell_index": int(i),
            "D_eq_mm": float(diameters[i]),
            "size_class": size_class(diameters[i]),
            "target_mm3": float(target[i]),
            "actual_mm3": float(actual[i]),
            "rel": float(rel[i]),
            "abs_dev_mm3": float(dev[i]),
            "virtual": bool(virt[i]),
            "binding": bool(binding[i]),
        }
        for i in order
        if over_old[i]
    ]
    tot_t = float(target.sum())
    tot_a = float(actual.sum())
    agg_signed = tot_a / tot_t - 1.0 if tot_t else 0.0
    n_binding = int(binding.sum())
    return {
        "rel_tol": float(rel_tol),
        "abs_floor_mm3": float(abs_floor_mm3),
        "agg_rel_max": float(agg_rel_max),
        "n_cells": int(len(target)),
        "n_real": int((~virt).sum()),
        "n_virtual": int(virt.sum()),
        "n_over_old": int(over_old.sum()),
        "n_over_old_real": int((over_old & ~virt).sum()),
        "old_max_rel": float(rel[~virt].max()) if (~virt).any() else 0.0,
        "max_rel": float(rel[~virt].max()) if (~virt).any() else 0.0,
        "max_rel_all": float(rel.max()) if len(rel) else 0.0,
        "n_binding": n_binding,
        "new_binding_max_rel": float(rel[binding].max()) if n_binding else 0.0,
        "new_binding_max_abs_mm3": float(dev[binding].max()) if n_binding else 0.0,
        "over_max_abs_mm3": float(dev[over_old].max()) if over_old.any() else 0.0,
        "over_max_rel": float(rel[over_old].max()) if over_old.any() else 0.0,
        "sum_target_mm3": tot_t,
        "sum_actual_mm3": tot_a,
        "agg_rel": abs(agg_signed),
        "agg_rel_signed": agg_signed,
        "verdict_cell": "PASS" if n_binding == 0 else "FAIL",
        "verdict_aggregate": "PASS"
        if abs(agg_signed) <= float(agg_rel_max)
        else "FAIL",
        "over": rows,
    }


def summarize(gate: dict) -> str:
    return f"(d) new basis: rel>{gate['rel_tol']:g} and |dV|>{gate['abs_floor_mm3']:g} mm^3 => {gate['n_binding']} cells over gate; old basis: rel>{gate['rel_tol']:g} => {gate['n_over_old']} cells (max rel {gate['old_max_rel']:.4e}, max |dV| {gate['over_max_abs_mm3']:.4e} mm^3); (e) aggregate |sum(actual)/sum(target)-1| = {gate['agg_rel']:.4e} <= {gate['agg_rel_max']:.0e}"
