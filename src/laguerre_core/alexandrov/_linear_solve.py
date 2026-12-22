from __future__ import annotations
import numpy as np
from scipy.sparse import csc_matrix, eye
from scipy.sparse import diags as diags_sparse
from scipy.sparse.linalg import lsmr
from laguerre_core.contracts.sparse_direct import direct_solve

__all__ = [
    "_solve_weight_step",
    "_run_linear_solve",
    "_jacobi_preconditioner",
    "_apply_trust_radius",
    "_clip_weight_step_norm",
    "vanishing_cell_diagonal_regularization",
]
from laguerre_core.alexandrov._active_constraints import (
    build_active_constraint_plan,
    center_unanchored_component_steps,
    require_compatible_component_residuals,
)
from laguerre_core.contracts.protocols import EPS


def _symmetrically_scale_jacobian(
    j_active: csc_matrix, r_active: np.ndarray
) -> tuple[csc_matrix, np.ndarray, np.ndarray]:
    from scipy.sparse import diags as _diags

    diag = np.abs(j_active.diagonal())
    with np.errstate(divide="ignore", invalid="ignore"):
        d_inv_sqrt = np.where(diag > EPS, 1.0 / np.sqrt(diag), 1.0)
    d_inv = _diags(d_inv_sqrt, format="csc")
    j_scaled = d_inv @ j_active @ d_inv
    r_scaled = d_inv_sqrt * r_active
    return (j_scaled.tocsc(), r_scaled, d_inv_sqrt)


def vanishing_cell_diagonal_regularization(
    j_diagonal: np.ndarray, *, reg_factor: float, vanish_frac: float = 1e-06
) -> np.ndarray:
    diag = np.abs(np.asarray(j_diagonal, dtype=float))
    reg = np.zeros(diag.shape, dtype=float)
    if float(reg_factor) <= 0.0 or diag.size == 0:
        return reg
    finite = diag[np.isfinite(diag)]
    if finite.size == 0:
        return reg
    scale = float(np.median(finite))
    if not np.isfinite(scale) or scale <= 0.0:
        return reg
    vanishing = ~np.isfinite(diag) | (diag <= float(vanish_frac) * scale)
    reg[vanishing] = float(reg_factor) * scale
    return reg


def _solve_weight_step(
    *,
    jacobian: csc_matrix,
    residual: np.ndarray,
    damping: float,
    active_indices: np.ndarray | None = None,
    linear_solver: str = "direct",
    target_volumes: np.ndarray | None = None,
    damping_mode: str = "uniform",
    schwarz_preconditioner: object | None = None,
    empty_cell_diag_reg: float = 0.0,
    empty_cell_diag_frac: float = 1e-06,
) -> tuple[np.ndarray, float]:
    residual_arr = np.asarray(residual, dtype=float)
    n = len(residual_arr)
    if active_indices is None:
        active_indices = np.arange(n, dtype=int)
    active_arr = np.asarray(active_indices, dtype=int)
    n_active = int(len(active_arr))
    if n_active == 0 or n == 0:
        return (np.zeros(n, dtype=float), 0.0)
    j_active = jacobian[np.ix_(active_arr, active_arr)]
    r_active = residual_arr[active_arr]
    j_original = j_active.tocsr()
    plan = build_active_constraint_plan(j_original)
    if float(damping) <= 0.0:
        require_compatible_component_residuals(plan, r_active)
    for _component in plan.components:
        if _component.anchored:
            continue
        _pos = _component.positions
        r_active[_pos] -= float(np.mean(r_active[_pos]))
    if damping_mode == "per_volume" and target_volumes is not None:
        tv = np.asarray(target_volumes, dtype=float)[active_arr]
        v_median = float(np.median(tv[tv > 1e-12])) if np.any(tv > 1e-12) else 1.0
        lambda_i = float(damping) * np.clip(
            v_median / np.maximum(tv, 1e-12), 1.0, 100.0
        )
        d_damp = diags_sparse(lambda_i, format="csc")
    else:
        d_damp = None
    d_vanish = None
    if float(damping) > 0.0 or d_damp is not None:
        _vanish_reg = vanishing_cell_diagonal_regularization(
            j_active.diagonal(),
            reg_factor=float(empty_cell_diag_reg),
            vanish_frac=float(empty_cell_diag_frac),
        )
        if _vanish_reg.any():
            d_vanish = diags_sparse(_vanish_reg, format="csc")
    d_inv_sqrt = None
    if n_active > 2:
        j_active, r_active_scaled, d_inv_sqrt = _symmetrically_scale_jacobian(
            j_active, r_active
        )
        r_solve = r_active_scaled
        if d_damp is not None:
            d_sp = diags_sparse(d_inv_sqrt, format="csc")
            d_damp = d_sp @ d_damp @ d_sp
        if d_vanish is not None:
            d_sp = diags_sparse(d_inv_sqrt, format="csc")
            d_vanish = d_sp @ d_vanish @ d_sp
    else:
        r_solve = r_active
    delta_active = np.zeros(n_active, dtype=float)
    _damped = float(damping) > 0.0 or d_damp is not None or d_vanish is not None
    for component in plan.components:
        free = component.positions if _damped else component.free_positions
        if len(free) == 0:
            continue
        system = j_active[np.ix_(free, free)].tocsc()
        if d_damp is not None:
            system = system + d_damp[np.ix_(free, free)].tocsc()
        else:
            system = system + float(damping) * eye(len(free), format="csc", dtype=float)
        if d_vanish is not None:
            system = system + d_vanish[np.ix_(free, free)].tocsc()
        component_delta, _solve_elapsed_ms, _solve_strategy = _run_linear_solve(
            system=system,
            rhs=r_solve[free],
            strategy=str(linear_solver),
            schwarz_preconditioner=schwarz_preconditioner
            if plan.is_legacy_single_gauge
            else None,
        )
        delta_active[free] = component_delta
    if d_inv_sqrt is not None:
        delta_active = d_inv_sqrt * delta_active
    center_unanchored_component_steps(delta_active, plan)
    r_orig = residual_arr[active_arr]
    linear_term = float(np.dot(r_orig, delta_active))
    if d_inv_sqrt is not None:
        j_orig = jacobian[np.ix_(active_arr, active_arr)]
    else:
        j_orig = j_active
    quad_term = float(0.5 * delta_active @ (j_orig @ delta_active))
    predicted_reduction = max(linear_term - quad_term, 0.0)
    delta = np.zeros(n, dtype=float)
    delta[active_arr] = delta_active
    return (delta, predicted_reduction)


def _run_linear_solve(
    *,
    system: csc_matrix,
    rhs: np.ndarray,
    strategy: str = "direct",
    schwarz_preconditioner: object | None = None,
):
    import time as _time

    rhs_arr = np.asarray(rhs, dtype=float)
    _t0 = _time.perf_counter()
    if strategy == "direct":
        try:
            sol = direct_solve(system, rhs_arr)
            return (sol, (_time.perf_counter() - _t0) * 1000.0, "direct")
        except (RuntimeError, ValueError):
            sol = np.asarray(
                lsmr(system, rhs_arr, atol=1e-10, btol=1e-10)[0], dtype=float
            )
            return (sol, (_time.perf_counter() - _t0) * 1000.0, "direct_fallback_lsmr")
    if strategy == "schwarz_cg":
        from scipy.sparse.linalg import cg as _cg_schwarz

        try:
            m = (
                schwarz_preconditioner
                if schwarz_preconditioner is not None
                else _jacobi_preconditioner(system)
            )
            sol, info = _cg_schwarz(
                system, rhs_arr, M=m, atol=1e-10, rtol=1e-08, maxiter=300
            )
            if info == 0:
                return (
                    np.asarray(sol, dtype=float),
                    (_time.perf_counter() - _t0) * 1000.0,
                    "schwarz_cg",
                )
        except (RuntimeError, ValueError, TypeError):
            pass
        try:
            sol = direct_solve(system, rhs_arr)
            return (
                sol,
                (_time.perf_counter() - _t0) * 1000.0,
                "schwarz_cg_fallback_direct",
            )
        except (RuntimeError, ValueError):
            sol = np.asarray(
                lsmr(system, rhs_arr, atol=1e-10, btol=1e-10)[0], dtype=float
            )
            return (
                sol,
                (_time.perf_counter() - _t0) * 1000.0,
                "schwarz_cg_fallback_lsmr",
            )
    if strategy == "cg":
        from scipy.sparse.linalg import cg

        try:
            m = _jacobi_preconditioner(system)
            sol, info = cg(system, rhs_arr, M=m, atol=1e-10, maxiter=500)
            if info == 0:
                return (
                    np.asarray(sol, dtype=float),
                    (_time.perf_counter() - _t0) * 1000.0,
                    "cg",
                )
        except (RuntimeError, ValueError, TypeError):
            pass
        return _run_linear_solve(system=system, rhs=rhs_arr, strategy="direct")
    if strategy == "minres":
        from scipy.sparse.linalg import minres

        try:
            m = _jacobi_preconditioner(system)
            sol, info = minres(system, rhs_arr, M=m, atol=1e-10, maxiter=500)
            if info == 0:
                return (
                    np.asarray(sol, dtype=float),
                    (_time.perf_counter() - _t0) * 1000.0,
                    "minres",
                )
        except (RuntimeError, ValueError, TypeError):
            pass
        return _run_linear_solve(system=system, rhs=rhs_arr, strategy="direct")
    from scipy.sparse.linalg import cg as _cg_auto
    from scipy.sparse.linalg import minres as _minres_auto

    m = _jacobi_preconditioner(system)
    try:
        sol, info = _cg_auto(system, rhs_arr, M=m, atol=1e-10, maxiter=500)
        if info == 0:
            return (
                np.asarray(sol, dtype=float),
                (_time.perf_counter() - _t0) * 1000.0,
                "auto_cg",
            )
    except (RuntimeError, ValueError, TypeError):
        pass
    try:
        sol, info = _minres_auto(system, rhs_arr, M=m, atol=1e-10, maxiter=500)
        if info == 0:
            return (
                np.asarray(sol, dtype=float),
                (_time.perf_counter() - _t0) * 1000.0,
                "auto_minres",
            )
    except (RuntimeError, ValueError, TypeError):
        pass
    return _run_linear_solve(system=system, rhs=rhs_arr, strategy="direct")


def _jacobi_preconditioner(system: csc_matrix):
    d = system.diagonal()
    with np.errstate(divide="ignore"):
        inv_d = np.where(np.abs(d) > 1e-15, 1.0 / d, 1.0)
    m = csc_matrix(
        (inv_d, (np.arange(len(inv_d)), np.arange(len(inv_d)))),
        shape=system.shape,
        dtype=float,
    )

    class _JacobiPreconditioner:
        def matvec(self, x):
            return m @ x

        @property
        def shape(self):
            return m.shape

        @property
        def dtype(self):
            return m.dtype

    return _JacobiPreconditioner()


def _apply_trust_radius(
    *,
    delta: np.ndarray,
    trust_radius: float,
    trust_radius_mode: str = "uniform",
    target_volumes: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    active_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    delta_arr = np.asarray(delta, dtype=float)
    if delta_arr.size <= 0:
        return (delta_arr.copy(), False)
    radius = float(trust_radius)
    if not np.isfinite(radius) or radius <= 0.0:
        return (delta_arr.copy(), False)
    if trust_radius_mode == "per_particle" and target_volumes is not None:
        vols = np.asarray(target_volumes, dtype=float)
        radii_sq = np.power(np.maximum(3.0 * vols / (4.0 * np.pi), 1e-09), 2.0 / 3.0)
        per_particle_limit = radius * radii_sq
        clipped = np.clip(delta_arr, -per_particle_limit, per_particle_limit)
        hit = bool(np.any(clipped != delta_arr))
        return (clipped, hit)
    delta_norm = float(np.linalg.norm(delta_arr))
    if delta_norm <= radius or delta_norm <= EPS:
        return (delta_arr.copy(), False)
    return (np.asarray(delta_arr * (radius / delta_norm), dtype=float), True)


def _clip_weight_step_norm(*, delta: np.ndarray, max_norm: float) -> np.ndarray:
    clipped, _hit = _apply_trust_radius(
        delta=delta, trust_radius=float(max_norm), trust_radius_mode="uniform"
    )
    return clipped
