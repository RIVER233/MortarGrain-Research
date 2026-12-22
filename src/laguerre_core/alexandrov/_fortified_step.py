from __future__ import annotations
import numpy as np
from scipy.sparse import csc_matrix, eye
from scipy.sparse import diags as sp_diags
from laguerre_core.alexandrov._active_constraints import (
    build_active_constraint_plan,
    center_unanchored_component_steps,
    require_compatible_component_residuals,
)
from laguerre_core.alexandrov._linear_solve import (
    vanishing_cell_diagonal_regularization,
)
from laguerre_core.contracts.protocols import EPS
from laguerre_core.contracts.sparse_direct import direct_solve


def solve_fortified_step(
    *,
    jacobian: csc_matrix,
    residual: np.ndarray,
    damping: float,
    active_indices: np.ndarray | None = None,
    current_volumes: np.ndarray,
    target_volumes: np.ndarray,
    linear_solver: str = "direct",
    log_barrier_mu: float = 0.0,
    per_volume_damping: bool = True,
    schwarz_preconditioner: object | None = None,
    empty_cell_diag_reg: float = 0.0,
    empty_cell_diag_frac: float = 1e-06,
) -> tuple[np.ndarray, float, str]:
    residual_arr = np.asarray(residual, dtype=float)
    n = len(residual_arr)
    if active_indices is None:
        active_indices = np.arange(n, dtype=int)
    active_arr = np.asarray(active_indices, dtype=int)
    n_active = int(len(active_arr))
    if n_active == 0 or n == 0:
        return (np.zeros(n, dtype=float), 0.0, "trivial")
    j_active = jacobian[np.ix_(active_arr, active_arr)]
    r_active = residual_arr[active_arr]
    j_original = j_active.tocsr()
    plan = build_active_constraint_plan(j_original)
    cv_active = np.asarray(current_volumes, dtype=float)[active_arr]
    tv_active = np.asarray(target_volumes, dtype=float)[active_arr]
    _mu = float(log_barrier_mu)
    _barrier_active = False
    if _mu > 0 and np.any(cv_active > EPS) and np.any(tv_active > EPS):
        j_diag = np.abs(j_active.diagonal())
        _barrier_mask = (cv_active > EPS) & (j_diag > 1e-08)
        if np.any(_barrier_mask):
            _barrier_active = True
            v_safe = np.maximum(cv_active, EPS)
            _strength = _mu * np.where(_barrier_mask, tv_active, 0.0)
            barrier_diag = _strength * j_diag / (v_safe * v_safe)
            barrier_rhs = _strength * j_diag / v_safe
            j_active = j_active + sp_diags(barrier_diag, format="csc")
            r_active = r_active + barrier_rhs
    if float(damping) <= 0.0 and (not _barrier_active):
        require_compatible_component_residuals(plan, r_active)
    for _component in plan.components:
        if _component.anchored:
            continue
        _pos = _component.positions
        r_active[_pos] -= float(np.mean(r_active[_pos]))
    if per_volume_damping:
        tv = np.asarray(target_volumes, dtype=float)[active_arr]
        v_median = float(np.median(tv[tv > 1e-12])) if np.any(tv > 1e-12) else 1.0
        lambda_i = float(damping) * np.clip(
            v_median / np.maximum(tv, 1e-12), 1.0, 100.0
        )
        d_damp = sp_diags(lambda_i, format="csc")
    else:
        d_damp = float(damping) * eye(n_active, format="csc")
    if float(damping) > 0.0 or _barrier_active:
        _vanish_reg = vanishing_cell_diagonal_regularization(
            j_active.diagonal(),
            reg_factor=float(empty_cell_diag_reg),
            vanish_frac=float(empty_cell_diag_frac),
        )
        if _vanish_reg.any():
            d_damp = d_damp + sp_diags(_vanish_reg, format="csc")
    j_reg = j_active + d_damp
    dw_active = np.zeros(n_active, dtype=float)
    strategies: list[str] = []
    _damped = float(damping) > 0.0 or _barrier_active
    for component in plan.components:
        free = component.positions if _damped else component.free_positions
        if len(free) == 0:
            continue
        j_sub = j_reg[np.ix_(free, free)].tocsc()
        r_sub = r_active[free]
        try:
            _ls = str(linear_solver)
            if _ls == "schwarz_cg":
                from scipy.sparse.linalg import cg as _cg_sch

                m = schwarz_preconditioner if plan.is_legacy_single_gauge else None
                dw_sub, info = _cg_sch(
                    j_sub, r_sub, M=m, atol=1e-10, rtol=1e-08, maxiter=300
                )
                if info == 0:
                    strategy = "fortified_schwarz_cg"
                else:
                    dw_sub = direct_solve(j_sub, r_sub)
                    strategy = "fortified_schwarz_cg_fallback"
            elif _ls in ("cg", "auto"):
                from scipy.sparse.linalg import cg
                from laguerre_core.alexandrov._linear_solve import (
                    _jacobi_preconditioner,
                )

                m_jacobi = _jacobi_preconditioner(j_sub)
                dw_sub, info = cg(j_sub, r_sub, M=m_jacobi, atol=1e-10, maxiter=500)
                if info == 0:
                    strategy = "fortified_cg"
                else:
                    dw_sub = direct_solve(j_sub, r_sub)
                    strategy = "fortified_cg_fallback"
            elif _ls == "direct":
                dw_sub = direct_solve(j_sub, r_sub)
                strategy = "fortified_direct"
            elif _ls == "minres":
                from scipy.sparse.linalg import minres

                dw_sub, info = minres(j_sub, r_sub, atol=1e-10, maxiter=500)
                if info != 0:
                    dw_sub = direct_solve(j_sub, r_sub)
                strategy = "fortified_minres"
            else:
                from scipy.sparse.linalg import cg
                from laguerre_core.alexandrov._linear_solve import (
                    _jacobi_preconditioner,
                )

                m_jacobi = _jacobi_preconditioner(j_sub)
                dw_sub, info = cg(j_sub, r_sub, M=m_jacobi, atol=1e-10, maxiter=500)
                if info == 0:
                    strategy = "fortified_cg"
                else:
                    dw_sub = direct_solve(j_sub, r_sub)
                    strategy = "fortified_cg_fallback"
        except Exception:
            dw_sub = direct_solve(j_sub, r_sub)
            strategy = "fortified_direct_fallback"
        dw_active[free] = dw_sub
        strategies.append(strategy)
    center_unanchored_component_steps(dw_active, plan)
    _linear = float(np.dot(r_active, dw_active))
    _quad = float(0.5 * dw_active @ (j_active @ dw_active))
    predicted_reduction = max(_linear - _quad, 0.0)
    delta = np.zeros(n, dtype=float)
    delta[active_arr] = dw_active
    strategy = "+".join(sorted(set(strategies))) if strategies else "trivial"
    strategy_name = (
        f"{strategy}(μ={log_barrier_mu:.0e})" if _barrier_active else strategy
    )
    return (delta, predicted_reduction, strategy_name)
