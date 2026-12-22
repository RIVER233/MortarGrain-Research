from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from laguerre_core.contracts.sparse_direct import direct_solve
from laguerre_core.free_domain._clip import FreeCells, clip_cells, free_cells
from laguerre_core.free_domain._obstacles import ObstacleSet

__all__ = ["FreeDomainSolveResult", "free_domain_jacobian", "solve_free_domain_weights"]


def free_domain_jacobian(
    free: FreeCells, face_free_area: np.ndarray, n_seeds: int | None = None
) -> sp.csr_matrix:
    n = free.n
    n_seeds = 0 if n_seeds is None else int(n_seeds)
    if n:
        n_seeds = max(n_seeds, int(free.cell_ids.max()) + 1)
        if len(free.face_adjacent):
            n_seeds = max(n_seeds, int(free.face_adjacent.max()) + 1)
    n_seeds = max(n_seeds, n, 1)
    owner = np.repeat(free.cell_ids, np.diff(free.cell_ptr))
    nrm = np.linalg.norm(free.face_normal, axis=1)
    coef = face_free_area / np.maximum(nrm, 1e-300)
    adj = free.face_adjacent
    is_bis = (adj >= 0) & (adj < n_seeds)
    diag = np.bincount(owner[is_bis], weights=coef[is_bis], minlength=n_seeds)
    pair = is_bis & (owner < adj)
    rows = np.concatenate([owner[pair], adj[pair]])
    cols = np.concatenate([adj[pair], owner[pair]])
    vals = -np.concatenate([coef[pair], coef[pair]])
    mat = sp.coo_matrix(
        (
            np.concatenate([diag, vals]),
            (
                np.concatenate([np.arange(n_seeds), rows]),
                np.concatenate([np.arange(n_seeds), cols]),
            ),
        ),
        shape=(n_seeds, n_seeds),
    ).tocsr()
    return mat


@dataclass
class FreeDomainSolveResult:
    points: np.ndarray
    weights: np.ndarray
    target: np.ndarray
    free_volume: np.ndarray
    cell_ids: np.ndarray
    max_rel: float
    rms_rel: float
    iters: int
    wall_s: float
    history: list = field(default_factory=list)
    free: FreeCells | None = None
    clip: object | None = None


def _evaluate(
    pts: np.ndarray,
    w: np.ndarray,
    obstacles: ObstacleSet,
    domain_spec: dict,
    n_threads: int,
):
    fc = free_cells(pts, w, domain_spec)
    res = clip_cells(fc, obstacles, n_threads=n_threads)
    return (fc, res)


def solve_free_domain_weights(
    points: np.ndarray,
    weights0: np.ndarray,
    targets: np.ndarray,
    obstacles: ObstacleSet,
    domain_spec: dict,
    *,
    max_iter: int = 40,
    tol: float = 0.002,
    verbose: bool = True,
    n_threads: int = 0,
    ridge: float = 1e-09,
    step_cap: float = 1.0,
    revive: float = 0.25,
    phase1_iters: int = 12,
    phase1_damping: float = 0.5,
    log_every: int = 1,
    select_by: str = "max_rel",
    max_trials: int = 14,
    jacobi_fallback: bool = False,
    line_search_rel: bool = False,
) -> FreeDomainSolveResult:
    if select_by not in ("max_rel", "rms_rel"):
        raise ValueError(f"select_by must be max_rel or rms_rel, got {select_by!r}")
    _key = (lambda mr, rr: mr) if select_by == "max_rel" else lambda mr, rr: rr
    pts = np.ascontiguousarray(points, dtype=float)
    tgt = np.asarray(targets, dtype=float)
    n = len(pts)
    w = np.asarray(weights0, dtype=float).copy()
    w -= w.mean()
    cap0 = step_cap * np.power(np.maximum(tgt, 1e-12), 2.0 / 3.0)
    t0 = time.time()
    hist: list[dict] = []
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray, FreeCells, object] | None = (
        None
    )

    def full_volumes(fc: FreeCells, res) -> np.ndarray:
        v = np.zeros(n, dtype=float)
        v[fc.cell_ids] = res.free_volume
        return v

    fc = res = None
    v = None
    omega = float(tgt.sum())
    for it in range(int(max_iter)):
        fc, res = _evaluate(pts, w, obstacles, domain_spec, n_threads)
        v = full_volumes(fc, res)
        present = fc.cell_ids
        pmask = np.zeros(n, dtype=bool)
        pmask[present] = True
        miss = ~pmask
        tgt_eff = tgt.copy()
        if miss.any():
            tgt_eff[present] = tgt[present] * (omega / tgt[present].sum())
        rel = np.abs(v - tgt) / tgt
        max_rel, rms_rel = (float(rel.max()), float(np.sqrt(np.mean(rel**2))))
        hist.append(
            {
                "it": it,
                "max_rel": max_rel,
                "rms_rel": rms_rel,
                "n_cells": int(fc.n),
                "wall_s": time.time() - t0,
            }
        )
        if verbose and it % max(1, int(log_every)) == 0:
            print(
                f"  [obs] it {it:3d}  max|dV|/V={max_rel:.4f}  rms={rms_rel:.4f}  cells={fc.n}/{n}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if best is None or _key(max_rel, rms_rel) < best[0]:
            best = (
                _key(max_rel, rms_rel),
                w.copy(),
                v.copy(),
                fc.cell_ids.copy(),
                fc,
                res,
            )
        if _key(max_rel, rms_rel) < tol:
            break
        J = free_domain_jacobian(fc, res.face_free_area, n_seeds=n)
        if it < int(phase1_iters):
            diag = np.asarray(J.diagonal()).ravel()
            diag = np.maximum(diag, 0.5 * np.power(np.maximum(tgt, 1e-12), 1.0 / 3.0))
            dw = phase1_damping * (tgt_eff - v) / diag
        else:
            rhs = np.zeros(n)
            rhs[present] = -(v - tgt_eff)[present]
            if miss.any():
                extra = sp.coo_matrix(
                    (
                        np.ones(int(miss.sum())),
                        (np.nonzero(miss)[0], np.nonzero(miss)[0]),
                    ),
                    shape=(n, n),
                )
                J = (J + extra).tocsr()
                rhs[miss] = revive * np.power(np.maximum(tgt[miss], 1e-12), 2.0 / 3.0)
            rhs[present] -= rhs[present].mean()
            J = J + sp.eye(n, format="csr") * (ridge * max(J.diagonal().mean(), 1e-12))
            try:
                dw = direct_solve(J, rhs)
            except Exception:
                dw = spla.lsmr(J, rhs, atol=1e-12, btol=1e-12, maxiter=400)[0]
        if not np.all(np.isfinite(dw)):
            if verbose:
                print("  [obs] non-finite step — stopping", flush=True)
            break
        cap = np.maximum(cap0, step_cap * np.power(np.maximum(v, 1e-12), 2.0 / 3.0))
        dw = np.clip(dw, -cap, cap)
        step = 1.0
        improved = False
        n_trials = 0

        def _merit(vv: np.ndarray, _t: np.ndarray = tgt_eff) -> float:
            d = vv - _t
            return (
                float(np.linalg.norm(d / _t))
                if line_search_rel
                else float(np.linalg.norm(d))
            )

        base_norm = _merit(v)
        for _ in range(max(1, int(max_trials))):
            w_try = w + step * dw
            w_try -= w_try.mean()
            fc_t, res_t = _evaluate(pts, w_try, obstacles, domain_spec, n_threads)
            n_trials += 1
            v_t = full_volumes(fc_t, res_t)
            if _merit(v_t) < base_norm:
                w, fc, res, v = (w_try, fc_t, res_t, v_t)
                improved = True
                break
            step *= 0.5
        if hist:
            hist[-1]["n_trials"] = n_trials
        if not improved:
            if not jacobi_fallback:
                if verbose:
                    print("  [obs] line search failed — stopping", flush=True)
                break
            diag_j = np.maximum(
                np.asarray(J.diagonal()).ravel(),
                0.5 * np.power(np.maximum(tgt, 1e-12), 1.0 / 3.0),
            )
            dw_j = phase1_damping * (tgt_eff - v) / diag_j
            w_try = w + dw_j
            w_try -= w_try.mean()
            fc_t, res_t = _evaluate(pts, w_try, obstacles, domain_spec, n_threads)
            w, fc, res, v = (w_try, fc_t, res_t, full_volumes(fc_t, res_t))
            if hist:
                hist[-1]["n_trials"] = n_trials + 1
                hist[-1]["jacobi_fallback"] = True
            if verbose:
                print("  [obs] line search failed — Jacobi fallback step", flush=True)
    assert best is not None
    _rel_f = np.abs(v - tgt) / tgt
    _key_f = _key(float(_rel_f.max()), float(np.sqrt(np.mean(_rel_f**2))))
    if _key_f < best[0]:
        best = (_key_f, w.copy(), v.copy(), fc.cell_ids.copy(), fc, res)
    _best_key, w_best, v_best, ids_best, fc_best, res_best = best
    rel = np.abs(v_best - tgt) / tgt
    return FreeDomainSolveResult(
        points=pts,
        weights=w_best,
        target=tgt,
        free_volume=v_best,
        cell_ids=ids_best,
        max_rel=float(rel.max()),
        rms_rel=float(np.sqrt(np.mean(rel**2))),
        iters=len(hist),
        wall_s=time.time() - t0,
        history=hist,
        free=fc_best,
        clip=res_best,
    )
