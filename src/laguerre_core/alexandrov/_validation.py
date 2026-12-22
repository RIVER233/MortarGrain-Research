from __future__ import annotations
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
import numpy as np

if TYPE_CHECKING:
    from laguerre_core.alexandrov._alexandrov_config import AlexandrovWeightSolveConfig
    from laguerre_core.alexandrov._alexandrov_state import AlexandrovSnapshot
__all__ = [
    "_validate_array",
    "_validate_target_volumes",
    "_validate_points",
    "_validate_weights",
    "_validate_target_sum",
    "_normalize_weights",
    "_stage_fractions",
    "_cells_to_snapshot",
    "estimate_initial_weights",
    "estimate_initial_weights_geometric",
]
from laguerre_core.alexandrov._globalization import picard_direction
from laguerre_core.contracts.protocols import EPS


def _validate_array(
    arr: np.ndarray,
    *,
    name: str,
    expected_ndim: int,
    expected_shape: tuple[int, ...] | None = None,
    expected_len: int | None = None,
    must_finite: bool = True,
    must_positive: bool = False,
) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.ndim != int(expected_ndim):
        raise ValueError(
            f"{name} must be a {expected_ndim}D array, got ndim={out.ndim}"
        )
    if expected_len is not None and len(out) != int(expected_len):
        raise ValueError(f"{name} length must be {int(expected_len)}, got {len(out)}")
    if expected_shape is not None and out.shape != expected_shape:
        raise ValueError(f"{name} shape must be {expected_shape}, got {out.shape}")
    if must_finite and (not np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be finite")
    if must_positive and np.any(out <= 0.0):
        raise ValueError(f"{name} must all be positive")
    return out


def _validate_target_volumes(target_volumes: np.ndarray) -> np.ndarray:
    return _validate_array(
        target_volumes, name="target_volumes", expected_ndim=1, must_positive=True
    )


def _validate_points(points: np.ndarray, *, expected_len: int) -> np.ndarray:
    out = _validate_array(
        points, name="points", expected_ndim=2, expected_len=expected_len
    )
    if out.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    return out


def _validate_weights(weights: np.ndarray, *, expected_len: int) -> np.ndarray:
    return _validate_array(
        weights, name="weights", expected_ndim=1, expected_len=expected_len
    )


def _validate_target_sum(
    *,
    target_volumes: np.ndarray,
    domain_spec: Mapping[str, object],
    config: AlexandrovWeightSolveConfig,
) -> None:
    from laguerre_core.packing.solver_core.geometry.domain_geometry import (
        domain_volume as _dom_vol,
    )

    total = float(np.sum(target_volumes))
    if "volume" in domain_spec:
        domain_v = float(domain_spec["volume"])
    else:
        domain_v = float(_dom_vol(dict(domain_spec)))
    rel_gap = abs(total - domain_v) / max(domain_v, EPS)
    if rel_gap > float(config.target_sum_tolerance):
        raise ValueError(
            f"pure Alexandrov solve requires sum(target_volumes) == domain_volume; got target_total={total:.12g}, domain_volume={domain_v:.12g}, relative_gap={rel_gap:.6g}"
        )


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    arr = np.asarray(weights, dtype=float).copy()
    if arr.size == 0:
        return arr
    arr -= float(np.mean(arr))
    return arr


def _stage_fractions(continuation_steps: int, *, power: float = 1.0) -> list[float]:
    n_steps = max(int(continuation_steps), 1)
    frac_power = max(float(power), 0.1)
    return [float((k / n_steps) ** frac_power) for k in range(1, n_steps + 1)]


def _cells_to_snapshot(*, cells: Sequence[object], count: int) -> AlexandrovSnapshot:
    from laguerre_core.alexandrov._alexandrov_state import (
        AlexandrovSnapshot as _Snapshot,
    )

    volumes = np.zeros(int(count), dtype=float)
    seen: set[int] = set()
    internal_faces = 0
    face_arrays = getattr(cells, "face_arrays", None)
    if face_arrays is not None:
        owner = np.asarray(face_arrays[0], dtype=np.int64)
        adjacent_arr = np.asarray(face_arrays[1], dtype=np.int64)
        ids = np.asarray([int(c.id) for c in cells], dtype=np.int64)
        vals = np.asarray(
            [float(getattr(c, "volume", 0.0)) for c in cells], dtype=float
        )
        ok = (ids >= 0) & (ids < int(count))
        volumes[ids[ok]] = np.maximum(vals[ok], 0.0)
        seen_arr = np.zeros(int(count), dtype=bool)
        seen_arr[ids[ok]] = True
        internal_faces = int(
            np.count_nonzero(
                (adjacent_arr > owner)
                & (adjacent_arr >= 0)
                & (adjacent_arr < int(count))
            )
        )
        return _Snapshot(
            volumes=volumes,
            missing_cell_ids=np.flatnonzero(~seen_arr).tolist(),
            internal_face_count=internal_faces,
            backend_cell_count=len(cells),
        )
    for cell in cells:
        cell_id = int(cell.id)
        if cell_id < 0 or cell_id >= int(count):
            continue
        seen.add(cell_id)
        volumes[cell_id] = max(float(getattr(cell, "volume", 0.0)), 0.0)
        for face in list(getattr(cell, "faces", []) or []):
            adjacent = int(face.get("adjacent_cell", -1))
            if adjacent > cell_id:
                internal_faces += 1
    missing = [idx for idx in range(int(count)) if idx not in seen]
    return _Snapshot(
        volumes=volumes,
        missing_cell_ids=missing,
        internal_face_count=internal_faces,
        backend_cell_count=len(cells),
    )


def estimate_initial_weights(
    *,
    target_volumes: np.ndarray,
    domain_spec: Mapping[str, object],
    beta: float = 1.0,
    mode: str = "radius_squared",
) -> np.ndarray:
    vols = np.asarray(target_volumes, dtype=float)
    if vols.size == 0:
        return np.empty(0, dtype=float)
    _mode = str(mode).strip().lower()
    if _mode == "volume_cbrt":
        raw = np.power(np.maximum(vols, 1e-12), 1.0 / 3.0)
    elif _mode == "log_volume":
        raw = np.log1p(np.maximum(vols, 0.0))
    else:
        radii = np.power(np.maximum(3.0 * vols / (4.0 * np.pi), 1e-09), 1.0 / 3.0)
        raw = radii * radii
    if beta <= 0.0:
        raw_dom = dict(domain_spec)
        limits = np.asarray(
            raw_dom.get("limits", [[0, 150], [0, 150], [0, 150]]), dtype=float
        )
        span = float(np.max(limits[:, 1] - limits[:, 0])) if limits.ndim == 2 else 150.0
        beta = 0.05 * span * span / max(float(np.mean(raw)), 1e-09)
    weights = np.clip(beta * raw, 0.0001, 1000000000.0)
    return _normalize_weights(weights)


def estimate_initial_weights_geometric(
    *,
    points: np.ndarray,
    target_volumes: np.ndarray,
    domain_spec: Mapping[str, object],
    damping: float = 0.001,
    logger: Any = None,
    revival_steps: int = 0,
) -> np.ndarray:
    import logging
    from laguerre_core.alexandrov._jacobian import build_weight_jacobian_from_cells
    from laguerre_core.tessellation.tessellation_backend import run_geogram_tessellation

    _log = logger if logger is not None else logging.getLogger(__name__)
    pts = np.asarray(points, dtype=float)
    vols = np.asarray(target_volumes, dtype=float)
    n = len(vols)
    if n == 0:
        return np.empty(0, dtype=float)
    if pts.ndim != 2 or pts.shape[0] != n or pts.shape[1] != 3:
        raise ValueError(f"points must be (n,3), got {pts.shape}; expected n={n}")
    w0 = estimate_initial_weights(
        target_volumes=vols, domain_spec=domain_spec, mode="volume_cbrt"
    )
    w = w0.copy()

    def _extract_volumes(cells: Any) -> tuple[np.ndarray, int]:
        v = np.zeros(n, dtype=float)
        n_present = 0
        for cell in cells:
            cid = int(getattr(cell, "id", -1))
            if 0 <= cid < n:
                v[cid] = max(float(getattr(cell, "volume", 0.0)), 0.0)
                n_present += 1
        return (v, n_present)

    try:
        cells = run_geogram_tessellation(
            points=pts, weights=w, domain_spec=dict(domain_spec), logger=_log
        )
    except Exception:
        _log.warning(
            "estimate_initial_weights_geometric: tessellation failed — returning scalar estimate"
        )
        return w0
    v_w, n_present = _extract_volumes(cells)
    _revival_cap = min(int(revival_steps), 4)
    if n_present < max(n // 2, 1) and _revival_cap > 0:
        for _step in range(_revival_cap):
            _prev_w = w
            _prev_cells = cells
            _prev_v = v_w
            _prev_present = n_present
            try:
                w = w + picard_direction(
                    current_volumes=v_w, target_volumes=vols, gauge_free=True
                )
                cells = run_geogram_tessellation(
                    points=pts, weights=w, domain_spec=dict(domain_spec), logger=_log
                )
            except Exception:
                _log.warning(
                    "estimate_initial_weights_geometric: revival tessellation failed — returning scalar estimate"
                )
                return w0
            v_w, n_present = _extract_volumes(cells)
            if n_present < _prev_present:
                _log.info(
                    "estimate_initial_weights_geometric: revival push decreased cells present (%d → %d) — reverting push",
                    _prev_present,
                    n_present,
                )
                w, cells, v_w, n_present = (
                    _prev_w,
                    _prev_cells,
                    _prev_v,
                    _prev_present,
                )
                break
            if n_present >= max(n // 2, 1):
                _log.info(
                    "estimate_initial_weights_geometric: revival step %d — %d/%d cells present",
                    _step + 1,
                    n_present,
                    n,
                )
                break
        if n_present < max(n // 2, 1):
            _log.warning(
                "estimate_initial_weights_geometric: revival exhausted (%d steps) — %d/%d cells present, returning scalar estimate",
                _revival_cap,
                n_present,
                n,
            )
            return w0
    rms_before = float(
        np.sqrt(
            np.mean(
                np.square((v_w[vols > 1e-12] - vols[vols > 1e-12]) / vols[vols > 1e-12])
            )
        )
    )
    if n_present < max(n // 2, 1):
        _log.warning(
            "estimate_initial_weights_geometric: only %d/%d cells present at scalar estimate — returning scalar estimate",
            n_present,
            n,
        )
        return w0
    if rms_before < 0.01:
        _log.info(
            "estimate_initial_weights_geometric: pre-correction RMS=%.2f%% already converged — no Newton step needed",
            rms_before * 100,
        )
        return w
    try:
        j_vw = build_weight_jacobian_from_cells(cells=cells, points=pts, count=n)
    except Exception:
        _log.warning(
            "estimate_initial_weights_geometric: Jacobian build failed — returning pre-correction estimate"
        )
        return w
    residual = vols - v_w
    _use_newton = rms_before < 2.0
    if _use_newton:
        try:
            from laguerre_core.alexandrov._linear_solve import _solve_weight_step

            delta_w, _ = _solve_weight_step(
                jacobian=j_vw,
                residual=residual,
                damping=float(damping),
                active_indices=None,
                linear_solver="auto",
            )
        except Exception:
            _log.warning(
                "estimate_initial_weights_geometric: sparse Newton failed — falling back to diagonal-Jacobi"
            )
            _use_newton = False
    if not _use_newton:
        diag = np.abs(np.asarray(j_vw.diagonal(), dtype=float))
        diag_ref = float(np.mean(diag[diag > 1e-12])) if np.any(diag > 1e-12) else 1.0
        diag_safe = np.where(diag > 1e-06 * diag_ref, diag, diag_ref)
        _d_jacobi = 0.5 if rms_before < 5.0 else 0.15
        delta_w = _d_jacobi * residual / diag_safe
        delta_w -= np.mean(delta_w)
    v_pred = v_w + j_vw.dot(delta_w)
    v_pred = np.clip(v_pred, 0.0, None)
    rms_pred = (
        float(
            np.sqrt(
                np.mean(
                    np.square(
                        (v_pred[vols > 1e-12] - vols[vols > 1e-12]) / vols[vols > 1e-12]
                    )
                )
            )
        )
        if np.any(vols > 1e-12)
        else 0.0
    )
    _log.info(
        "estimate_initial_weights_geometric: n=%d  scalar RMS=%.1f%%  →  predicted RMS=%.1f%%  method=%s  damping=%.1e",
        n,
        rms_before * 100,
        rms_pred * 100,
        "newton" if _use_newton else "jacobi",
        damping,
    )
    if rms_pred > rms_before * 1.5:
        _log.info(
            "estimate_initial_weights_geometric: predicted RMS %.1f%% > %.1f%% (1.5× pre-correction) — rejecting correction, returning pre-correction estimate",
            rms_pred * 100,
            rms_before * 100,
        )
        return w
    w_corrected = w + delta_w
    return _normalize_weights(w_corrected)
