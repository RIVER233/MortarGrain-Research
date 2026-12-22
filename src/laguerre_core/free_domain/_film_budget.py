from __future__ import annotations
import numpy as np

__all__ = [
    "form_gain_factors",
    "reallocate_film_budget",
    "reallocate_film_budget_form",
    "reallocate_film_budget_volume",
    "film_budget_report",
]
DEFAULT_ALPHA = 0.5
DEFAULT_FORM_GAIN = 0.15
DEFAULT_SIZE_TILT = 0.25
DEFAULT_SATURATION = 1.0
_MAX_PASSES = 64


def reallocate_film_budget(
    area_mm2: np.ndarray,
    diameter_mm: np.ndarray,
    total_mm3: float,
    *,
    alpha: float = DEFAULT_ALPHA,
    t_min_mm: float | None = None,
    t_max_mm: float | None = None,
) -> np.ndarray:
    a = np.asarray(area_mm2, dtype=float)
    d = np.asarray(diameter_mm, dtype=float)
    if a.shape != d.shape:
        raise ValueError(f"area {a.shape} and diameter {d.shape} must share a shape")
    if a.ndim != 1 or a.size == 0:
        raise ValueError("area and diameter must be non-empty 1-D arrays")
    if not np.isfinite(a).all() or (a <= 0.0).any():
        raise ValueError("area_mm2 must be finite and strictly positive")
    if not np.isfinite(d).all() or (d <= 0.0).any():
        raise ValueError("diameter_mm must be finite and strictly positive")
    total = float(total_mm3)
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"total_mm3 must be finite and positive, got {total_mm3!r}")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0 (0 = flat), got {alpha!r}")
    n = a.size
    if alpha == 0.0:
        t = np.full(n, total / float(a.sum()))
        if t_min_mm is not None:
            t = np.maximum(t, float(t_min_mm))
        if t_max_mm is not None:
            t = np.minimum(t, float(t_max_mm))
        _check_budget(a, t, total, alpha)
        return t
    if t_min_mm is not None and float(t_min_mm) * float(a.sum()) > total * (
        1.0 + 1e-12
    ):
        raise ValueError(
            f"hard floor {float(t_min_mm):.6g} mm on every particle needs {float(t_min_mm) * float(a.sum()):.6g} mm^3 > budget {total:.6g} mm^3"
        )
    return _spend_by_shape(
        a,
        d ** float(alpha),
        total,
        t_min_mm=t_min_mm,
        t_max_mm=t_max_mm,
        label=f"alpha={alpha:g}",
    )


def reallocate_film_budget_volume(
    area_mm2: np.ndarray,
    diameter_mm: np.ndarray,
    sphericity: np.ndarray,
    total_mm3: float,
    *,
    n: float = 2.0,
    t_min_mm: float | None = None,
    t_max_mm: float | None = None,
) -> np.ndarray:
    a = np.asarray(area_mm2, dtype=float)
    d = np.asarray(diameter_mm, dtype=float)
    psi = np.asarray(sphericity, dtype=float)
    if a.shape != d.shape or a.shape != psi.shape:
        raise ValueError(
            f"area {a.shape}, diameter {d.shape}, sphericity {psi.shape} must share a shape"
        )
    if a.ndim != 1 or a.size == 0:
        raise ValueError("area, diameter and sphericity must be non-empty 1-D arrays")
    if not np.isfinite(a).all() or (a <= 0.0).any():
        raise ValueError("area_mm2 must be finite and strictly positive")
    if not np.isfinite(d).all() or (d <= 0.0).any():
        raise ValueError("diameter_mm must be finite and strictly positive")
    if not np.isfinite(psi).all() or (psi <= 0.0).any():
        raise ValueError("sphericity must be finite and strictly positive")
    total = float(total_mm3)
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"total_mm3 must be finite and positive, got {total_mm3!r}")
    n = float(n)
    if not np.isfinite(n) or n < 0.0:
        raise ValueError(f"volume exponent n must be finite and >= 0, got {n!r}")
    shape = np.clip(psi, 0.3, 1.0) * d ** (n - 2.0)
    if not np.isfinite(shape).all() or (shape <= 0.0).any():
        raise ValueError(
            "volume-power film shape is not finite/positive (check n and d)"
        )
    return _spend_by_shape(
        a, shape, total, t_min_mm=t_min_mm, t_max_mm=t_max_mm, label=f"volume_n={n:g}"
    )


def _spend_by_shape(
    a: np.ndarray,
    shape: np.ndarray,
    total: float,
    *,
    t_min_mm: float | None,
    t_max_mm: float | None,
    label: str,
) -> np.ndarray:
    n = a.size
    t = np.zeros(n)
    free = np.ones(n, dtype=bool)
    remaining = total
    for _ in range(_MAX_PASSES):
        if not free.any():
            break
        k = remaining / float(a[free] @ shape[free])
        trial = shape[free] * k
        lo = np.zeros(trial.shape, dtype=bool)
        hi = np.zeros(trial.shape, dtype=bool)
        if t_min_mm is not None:
            lo = trial < float(t_min_mm)
        if t_max_mm is not None:
            hi = trial > float(t_max_mm)
        if not (lo | hi).any():
            t[free] = trial
            break
        idx = np.flatnonzero(free)[lo | hi]
        t[idx] = np.clip(trial[lo | hi], t_min_mm, t_max_mm)
        free[idx] = False
        remaining = total - float(a[~free] @ t[~free])
    t = np.clip(t, t_min_mm, t_max_mm)
    spent = float(a @ t)
    if abs(spent - total) > 1e-09 * max(abs(total), 1.0):
        raise ValueError(
            f"film allocator ({label}) broke the budget: spent {spent:.12g} vs budget {total:.12g} (the bounds leave no feasible split)"
        )
    return t


def _area_weighted_quantile(a: np.ndarray, x: np.ndarray, q: float) -> float:
    order = np.argsort(x)
    xs = np.asarray(x, float)[order]
    ws = np.asarray(a, float)[order]
    cw = np.cumsum(ws)
    if cw[-1] <= 0.0:
        return float(np.median(xs))
    return float(np.interp(float(q) * cw[-1], cw, xs))


def form_gain_factors(
    elongation: np.ndarray,
    flatness: np.ndarray,
    diameter_mm: np.ndarray,
    *,
    area_mm2: np.ndarray | None = None,
    gain: float = DEFAULT_FORM_GAIN,
    size_tilt: float = DEFAULT_SIZE_TILT,
    saturation: float = DEFAULT_SATURATION,
) -> np.ndarray:
    e = np.asarray(elongation, float)
    f = np.asarray(flatness, float)
    d = np.asarray(diameter_mm, float)
    if not e.shape == f.shape == d.shape:
        raise ValueError(
            f"elongation {e.shape}, flatness {f.shape}, diameter {d.shape} must share a shape"
        )
    if e.ndim != 1 or e.size == 0:
        raise ValueError("elongation/flatness/diameter must be non-empty 1-D arrays")
    if not (np.isfinite(e).all() and np.isfinite(f).all() and np.isfinite(d).all()):
        raise ValueError("elongation/flatness/diameter must be finite")
    if (e <= 0.0).any() or (f <= 0.0).any() or (d <= 0.0).any():
        raise ValueError("elongation/flatness/diameter must be strictly positive")
    if gain < 0.0:
        raise ValueError(f"gain must be >= 0 (0 = flat), got {gain!r}")
    if gain > 0.5:
        raise ValueError(
            f"gain must be <= 0.5 (a bounded wobble, not a re-split), got {gain!r}"
        )
    if gain == 0.0:
        return np.ones_like(e)
    if not np.isfinite(saturation) or saturation <= 0.0:
        raise ValueError(f"saturation must be finite and positive, got {saturation!r}")
    if not np.isfinite(size_tilt) or size_tilt < 0.0:
        raise ValueError(f"size_tilt must be finite and >= 0, got {size_tilt!r}")
    w = np.ones_like(e) if area_mm2 is None else np.asarray(area_mm2, float)
    if w.shape != e.shape:
        raise ValueError(f"area_mm2 {w.shape} != form {e.shape}")
    if not np.isfinite(w).all() or (w <= 0.0).any():
        raise ValueError("area_mm2 must be finite and strictly positive")
    tot = float(w.sum())

    def _z(x: np.ndarray) -> np.ndarray:
        mu = float(w @ x) / tot
        p25 = _area_weighted_quantile(w, x, 0.25)
        p75 = _area_weighted_quantile(w, x, 0.75)
        s = (p75 - p25) / 1.349
        if not np.isfinite(s) or s <= 0.0:
            s = float(np.sqrt(max(w @ (x - mu) ** 2 / tot, 0.0)))
        if not np.isfinite(s) or s <= 0.0:
            return np.zeros_like(x)
        return (x - mu) / s

    phi = 0.5 * (e - 1.0 + (f - 1.0))
    r = _z(phi) + float(size_tilt) * _z(np.log(d))
    h = np.tanh(r / float(saturation))
    hbar = float(w @ h) / tot
    dev = h - hbar
    scale = float(np.max(np.abs(dev)))
    if scale <= 0.0:
        return np.ones_like(e)
    g = 1.0 + float(gain) * dev / scale
    return np.clip(g, 1.0 - float(gain), 1.0 + float(gain))


def reallocate_film_budget_form(
    area_mm2: np.ndarray,
    diameter_mm: np.ndarray,
    total_mm3: float,
    *,
    elongation: np.ndarray,
    flatness: np.ndarray,
    gain: float = DEFAULT_FORM_GAIN,
    size_tilt: float = DEFAULT_SIZE_TILT,
    saturation: float = DEFAULT_SATURATION,
    t_min_mm: float | None = None,
    t_max_mm: float | None = None,
) -> np.ndarray:
    a = np.asarray(area_mm2, dtype=float)
    d = np.asarray(diameter_mm, dtype=float)
    if a.shape != d.shape:
        raise ValueError(f"area {a.shape} and diameter {d.shape} must share a shape")
    if a.ndim != 1 or a.size == 0:
        raise ValueError("area and diameter must be non-empty 1-D arrays")
    if not np.isfinite(a).all() or (a <= 0.0).any():
        raise ValueError("area_mm2 must be finite and strictly positive")
    if not np.isfinite(d).all() or (d <= 0.0).any():
        raise ValueError("diameter_mm must be finite and strictly positive")
    total = float(total_mm3)
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"total_mm3 must be finite and positive, got {total_mm3!r}")
    n = a.size
    g = form_gain_factors(
        elongation,
        flatness,
        d,
        area_mm2=a,
        gain=gain,
        size_tilt=size_tilt,
        saturation=saturation,
    )
    if float(gain) == 0.0:
        t = np.full(n, total / float(a.sum()))
        if t_min_mm is not None:
            t = np.maximum(t, float(t_min_mm))
        if t_max_mm is not None:
            t = np.minimum(t, float(t_max_mm))
        _check_budget(a, t, total, "form-gain=0")
        return t
    if t_min_mm is not None and float(t_min_mm) * float(a.sum()) > total * (
        1.0 + 1e-12
    ):
        raise ValueError(
            f"hard floor {float(t_min_mm):.6g} mm on every particle needs {float(t_min_mm) * float(a.sum()):.6g} mm^3 > budget {total:.6g} mm^3"
        )
    t = _spend_by_shape(
        a, g, total, t_min_mm=t_min_mm, t_max_mm=t_max_mm, label=f"form-gain={gain:g}"
    )
    if t_min_mm is None and t_max_mm is None:
        t = t * (total / float(a @ t))
    _check_budget(a, t, total, f"form-gain={gain:g}")
    return t


def _check_budget(a: np.ndarray, t: np.ndarray, total: float, label: object) -> None:
    spent = float(a @ t)
    if abs(spent - total) > 1e-09 * max(total, 1.0):
        raise ValueError(
            f"film allocator ({label}) broke the budget: spent {spent:.12g} vs budget {total:.12g} (the bounds leave no feasible split)"
        )


def film_budget_report(
    area_mm2: np.ndarray,
    t_mm: np.ndarray,
    *,
    diameter_mm: np.ndarray | None = None,
    bare_volume_mm3: np.ndarray | None = None,
) -> dict:
    a = np.asarray(area_mm2, dtype=float)
    t = np.asarray(t_mm, dtype=float)
    budget = float(a @ t)
    denom = float(a.sum())
    out: dict = {
        "n": int(a.size),
        "budget_mm3": budget,
        "area_mm2": denom,
        "t_area_weighted_mean_um": 1000.0 * budget / denom if denom > 0.0 else 0.0,
        "t_mean_um": 1000.0 * float(t.mean()),
        "t_p05_um": 1000.0 * float(np.percentile(t, 5)),
        "t_p50_um": 1000.0 * float(np.median(t)),
        "t_p95_um": 1000.0 * float(np.percentile(t, 95)),
        "t_min_um": 1000.0 * float(t.min()),
        "t_max_um": 1000.0 * float(t.max()),
    }
    if diameter_mm is not None:
        out["diameter_mm_p50"] = float(np.median(np.asarray(diameter_mm, dtype=float)))
    if bare_volume_mm3 is not None:
        v = np.asarray(bare_volume_mm3, dtype=float)
        out["shell_over_bare_volume"] = (
            float((a * t).sum() / v.sum()) if v.sum() > 0.0 else 0.0
        )
    return out
