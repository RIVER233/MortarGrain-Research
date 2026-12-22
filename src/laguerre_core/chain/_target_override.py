from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
import numpy as np

__all__ = ["apply_target_override"]
SUM_REL_TOL = 1e-06
FLOOR_REL_TOL = 1e-09


def apply_target_override(
    tgt: np.ndarray,
    path: str | Path,
    *,
    floor: np.ndarray | None = None,
    domain_volume: float | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, dict]:
    cur = np.asarray(tgt, dtype=float)
    z = np.load(Path(path), allow_pickle=True)
    if "target_full" in z.files:
        out = np.asarray(z["target_full"], dtype=float).copy()
        how = "target_full (full length)"
    elif "cell" in z.files and "target" in z.files:
        out = cur.copy()
        cells = np.asarray(z["cell"], np.int64)
        vals = np.asarray(z["target"], dtype=float)
        if len(cells) != len(vals):
            raise SystemExit(
                f"{path}: cell length {len(cells)} != target length {len(vals)}"
            )
        if len(cells) and (cells.min() < 0 or cells.max() >= len(cur)):
            raise SystemExit(
                f"{path}: cell index out of range ({cells.min()}..{cells.max()}, only {len(cur)} cells)"
            )
        out[cells] = vals
        how = f"cell+target (sparse, {len(cells)} entries)"
    else:
        raise SystemExit(
            f"{path}: no target_full and no cell+target: nothing to inject"
        )
    if len(out) != len(cur):
        raise SystemExit(
            f"{path}: injected vector length {len(out)} != current target length {len(cur)}"
        )
    s_before, s_after = (float(cur.sum()), float(out.sum()))
    if domain_volume is not None and s_before > 0.0:
        rel = (s_after - float(domain_volume)) / float(domain_volume)
        if abs(rel) > SUM_REL_TOL:
            raise SystemExit(
                f"{path}: injected vector Σ={s_after:.6f} differs from |Ω′| {float(domain_volume):.6f} by {rel * 100:+.4f} % (tolerance {SUM_REL_TOL * 100:g} %) — refusing injection. **Do not rescale silently here**: a Σ mismatch means the prescribing side used the wrong budget (a typical error is treating Σ target_full as allocatable slack and eating the mortar cells' reserve)."
            )
    info: dict = {
        "source": str(path),
        "how": how,
        "sum_before_mm3": s_before,
        "sum_after_mm3": s_after,
    }
    if floor is not None:
        fl = np.asarray(floor, dtype=float)
        bad = out < fl * (1.0 - FLOOR_REL_TOL) - FLOOR_REL_TOL
        info["n_below_floor"] = int(bad.sum())
        if bad.any():
            k = int(np.argmax(fl - out))
            raise SystemExit(
                f"{path}: {int(bad.sum())} cells pushed below the floor (worst #{k}: t={out[k]:.6e} < floor={fl[k]:.6e}) — the floor (solid + reserved texture shell) is a hard constraint; refusing injection."
            )
    rel_ch = np.abs(out - cur) / np.maximum(cur, 1e-30)
    ch = np.abs(out - cur) > 1e-12 * np.maximum(cur, 1e-30)
    info.update(
        {
            "n_cells": int(len(cur)),
            "n_changed": int(ch.sum()),
            "changed_share": float(ch.mean()),
            "n_up": int((out > cur).sum()),
            "n_down": int((out < cur).sum()),
            "rel_change_p50": float(np.median(rel_ch[ch])) if ch.any() else 0.0,
            "rel_change_p95": float(np.percentile(rel_ch[ch], 95)) if ch.any() else 0.0,
            "rel_change_max": float(rel_ch.max()),
        }
    )
    if log is not None:
        log(
            f"target override: {how} => changed {info['n_changed']} cells (up {info['n_up']} / down {info['n_down']}), relative change p50 {info['rel_change_p50'] * 100:.1f}% p95 {info['rel_change_p95'] * 100:.1f}% max {info['rel_change_max'] * 100:.1f}%; Σ {s_before:.4f} → {s_after:.4f} mm³"
        )
    return (out, info)
