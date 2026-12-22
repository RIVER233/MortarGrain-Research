from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import sys
import time
from pathlib import Path
from typing import NamedTuple
import numpy as np

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.alexandrov import AlexandrovWeightSolveConfig, AlexandrovWeightSolver
from laguerre_core.chain import _max_rel_gate
from laguerre_core.chain._script_log import log
from laguerre_core.chain._solve_cli import SolveConfig


class SolveLoopResult(NamedTuple):
    res: object
    pts: np.ndarray
    rad: np.ndarray
    tgt: np.ndarray
    fine_ids: np.ndarray
    is_virt: np.ndarray
    floor: np.ndarray
    tgt_table: np.ndarray
    n_drop: int
    fv: np.ndarray
    rounds: list
    solve_s: float
    solver_stop: dict | None


def run_solve_rounds(
    cfg,
    dom: dict,
    pts: np.ndarray,
    rad: np.ndarray,
    tgt: np.ndarray,
    fine_ids: np.ndarray,
    is_virt: np.ndarray,
    floor: np.ndarray,
    tgt_table: np.ndarray,
    n_drop: int,
    obs,
    tess,
    out: Path,
    reb: dict,
    room_floor_req,
    floor_solve: np.ndarray,
    hot_active: bool,
    w0: np.ndarray,
) -> SolveLoopResult:
    t_eval0 = time.time()
    ckpt_path = out / "solve_checkpoint.npz"
    stage_targets: list[tuple[float, np.ndarray]] = []
    if cfg.trace:
        _trace_solver(cfg, t_eval0)

    def _monitor(k: int, fv: np.ndarray, wts: np.ndarray, wall: float) -> None:
        from laguerre_core.alexandrov._diagnostics import _interpolate_stage_target
        from laguerre_core.alexandrov._validation import _stage_fractions

        if not stage_targets:
            base = fv.copy()
            for sf in _stage_fractions(int(cfg.stages), power=float(cfg.stage_power)):
                stage_targets.append(
                    (
                        sf,
                        _interpolate_stage_target(
                            base=base, target=tgt, fraction=sf, mode=str(cfg.cont_mode)
                        ),
                    )
                )
        rel = np.abs(fv - tgt) / tgt
        best_sf, best_rms = (0.0, float("inf"))
        for sf, t_s in stage_targets:
            r = float(np.sqrt((((fv - t_s) / t_s) ** 2).mean()))
            if r < best_rms:
                best_sf, best_rms = (sf, r)
        log(
            f"  eval {k:4d}  rms_stage={best_rms:.5f}@{best_sf:.3f}  rms_final={np.sqrt((rel**2).mean()):.4f}  alive={int((fv > 0).sum())}/{len(pts)}  geom={wall:.0f}s  wall={time.time() - t_eval0:.0f}s  max={rel.max():.4f}  dead={int((fv <= float(cfg.dead_vol_mm3)).sum())}"
        )
        np.savez(
            ckpt_path,
            points=pts,
            weights=wts,
            target=tgt,
            radii=rad,
            is_virtual=np.asarray(is_virt, dtype=bool)
            if len(is_virt) == len(pts)
            else np.zeros(len(pts), dtype=bool),
            free_volume=fv,
            n_evals=k,
            fine_ids=fine_ids,
        )

    tess.monitor = _monitor
    scfg = _solver_config(cfg)
    solver = AlexandrovWeightSolver(config=scfg, tessellation_fn=tess)
    _w0_tag = (
        "checkpoint"
        if cfg.resume_ckpt
        else "hot"
        if hot_active
        else cfg.w0_from
        if cfg.w0_from
        else cfg.w0
    )
    log(
        f"solve start: stages={cfg.stages} max_stage_iter={cfg.max_stage_iter} lin={cfg.lin} cont={cfg.cont_mode} w0={_w0_tag} damping_max={cfg.damping_max}"
    )
    t_solve = time.time()
    n_rounds = max(int(cfg.restarts), 1)
    rounds: list[dict] = []
    best_res, best_rms = (None, float("inf"))
    solver_stop: dict | None = None
    prev_dead = np.empty(0, dtype=np.int64)
    kick_log: list[dict] = []
    gate_totals: dict[str, int] = {}
    stage_totals: list[dict] = []
    stage_budget_hits = 0
    stage_budget_cap = 0
    _probe = None
    w = w0
    for rnd in range(n_rounds):
        res = solver.solve(
            target_volumes=tgt, points=pts, initial_weights=w, domain_spec=dom
        )
        fv = np.asarray(res.final_snapshot.volumes, dtype=float)
        rel = np.abs(fv - tgt) / tgt
        rms = float(np.sqrt((rel**2).mean()))
        dead = dead_cells(fv, tgt, tol_mm3=float(cfg.dead_vol_mm3))
        stop_now, dinfo = dead_stop(
            rms,
            dead,
            prev_dead,
            n_cells=len(pts),
            round_index=rnd,
            policy=str(cfg.dead_cell_policy),
            factor=float(cfg.dead_residual_factor),
        )
        _gates = dict((res.metadata or {}).get("line_search_gate_rejections") or {})
        for _g, _v in _gates.items():
            gate_totals[_g] = gate_totals.get(_g, 0) + int(_v)
        _meta_r = dict(res.metadata or {})
        for _s in list(_meta_r.get("stage_stats") or []):
            stage_totals.append({**dict(_s), "round": int(rnd)})
        stage_budget_hits += int(_meta_r.get("stage_eval_budget_hits") or 0)
        stage_budget_cap = int(_meta_r.get("max_stage_evals") or stage_budget_cap)
        rounds.append(
            {
                "round": rnd,
                "status": str(res.status),
                "reason": str(res.reason),
                "line_search_gate_rejections": _gates,
                "rms": rms,
                "max": float(rel.max()),
                "max_abs_mm3": float(np.abs(fv - tgt).max()),
                "iters": int(len(res.iterations)),
                "n_dead_cells": int(dead.size),
                "n_dead_carried": int(dinfo["n_carried"]),
                "dead_explained_factor": dinfo["explained_factor"],
                "missing": int(len(res.final_snapshot.missing_cell_ids)),
                "n_cells": int(len(pts)),
                "wall_s": float(time.time() - t_solve),
            }
        )
        if any(_gates.values()):
            log(
                "  line-search gate rejections this round: "
                + ", ".join((f"{k}={v}" for k, v in sorted(_gates.items()) if v))
            )
        log(
            f"solve round {rnd}: {res.status}/{res.reason} rms={rms:.5f} max={rel.max():.4f} max_abs={np.abs(fv - tgt).max():.3e} iters={len(res.iterations)} evals={int(_meta_r.get('n_evals') or 0)} missing={len(res.final_snapshot.missing_cell_ids)} dead={dead.size}  gates[rms {rms:.2e}/{cfg.stop_rms:g} max_rel {rel.max():.2e}/{cfg.max_rel_tol:g} max_abs {np.abs(fv - tgt).max():.2e}/{cfg.abs_vol_tol:g}]"
        )
        if dead.size:
            log(
                f"  dead cells (free volume <= {float(cfg.dead_vol_mm3):g} mm3 against a positive target): "
                + " | ".join(
                    (
                        _cell_tag(k, fine_ids, is_virt)
                        + f" target={tgt[k]:.3e} actual={fv[k]:.3e} floor={floor[k]:.3e}"
                        for k in dead[:5]
                    )
                )
            )
        if rms > float(cfg.stop_rms):
            _parts = []
            for _k in np.argsort(-rel)[:3]:
                _parts.append(
                    f"{_cell_tag(_k, fine_ids, is_virt)} target={tgt[_k]:.3e} actual={fv[_k]:.3e} rel={rel[_k] * 100:.2f}% floor={floor[_k]:.3e} actual/target={fv[_k] / max(tgt[_k], 1e-30):.3f}"
                )
            log("  rms is held by: " + " | ".join(_parts))
        if rms < best_rms:
            best_rms, best_res = (rms, res)
        w = res.final_weights
        if dead.size and float(cfg.dead_cell_kick) > 0.0:
            w, _kicks, _probe = _kick_dead_cells(
                w,
                pts,
                tgt,
                dead,
                obstacles=obs,
                box=float(cfg.box),
                fine_ids=fine_ids,
                is_virt=is_virt,
                max_expand=float(cfg.dead_cell_kick),
                probe=_probe,
            )
            kick_log.extend(_kicks)
            for _k in _kicks:
                log(
                    f"  dead-cell kick: {_k['tag']} target={_k['target']:.3e} -> {('dw=' + format(_k['dw'], '.5f') + ' mm2' if _k['reachable'] else 'NOT reachable')} ({_k['dw_steps']:+.2f} local d^2), free volume after the kick {_k['free_after_kick']:.3e} ({_k['n_probe']} probes)"
                )
        if str(res.status) == "solved":
            break
        if dead.size and stop_now:
            _has_virt = is_virt.size == len(tgt)
            _n_real = (
                int((~np.asarray(is_virt, dtype=bool)[dead]).sum())
                if _has_virt
                else int(dead.size)
            )
            _n_virt = int(dead.size - _n_real)
            solver_stop = {
                "reason": "infeasible_targets" if _n_real else "dead_mortar_cells",
                "round": int(rnd),
                "n_dead_cells": int(dead.size),
                "n_dead_real": _n_real,
                "n_dead_virtual": _n_virt,
                "policy": str(cfg.dead_cell_policy),
                "n_carried": int(dinfo["n_carried"]),
                "explained_factor": float(dinfo["explained_factor"]),
                "floor_rms": float(dinfo["floor_rms"]),
            }
            log(
                f"solve stopped after round {rnd}: {dead.size} cell(s) have no free volume against a positive target ({_n_real} real particle(s), {_n_virt} mortar), dead at the previous boundary too, and the residual is exactly their own contribution (rms {rms:.3e} vs sqrt(n_dead/n) {dinfo['floor_rms']:.3e}, x{dinfo['explained_factor']:.2f}) -- "
                + (
                    f"those particles have nowhere to be, so the pack cannot pass the per-cell acceptance and the remaining {n_rounds - rnd - 1} restart round(s) would only iterate a residual the weights cannot move"
                    if _n_real
                    else f"only the filler was squeezed out (the aggregate is untouched), but the remaining {n_rounds - rnd - 1} round(s) cannot serve it either"
                )
                + " (pass --dead-cell-policy continue to polish anyway)"
            )
            break
        if dead.size:
            log(
                f"  dead-cell check: {dead.size} dead ({dinfo['n_carried']} carried from the previous boundary) -- continuing: rms {rms:.3e} vs explained {dinfo['floor_rms']:.3e} (x{dinfo['explained_factor']:.2f}, limit x{cfg.dead_residual_factor:g})"
                + (
                    ""
                    if int(rnd) >= 1
                    else " and round 0 never stops (the between-round target rebalance is what repairs those cells)"
                )
                + ("" if dinfo["persisted"] else "; some are new this round")
            )
        prev_dead = dead
        if rnd + 1 < n_rounds and cfg.auto_prune > 0.0:
            ratio = fv / tgt
            n = int((ratio <= float(cfg.auto_prune)).sum())
            if n:
                if cfg.prune_mode == "rebalance":
                    tgt_before = tgt.copy()
                    _piece_cap = None
                    if cfg.piece_rebalance and room_floor_req is None:
                        _piece_cap, _pc = _piece_capacity_on_round(
                            cfg,
                            pts,
                            np.asarray(res.final_weights, float),
                            obs,
                            floor=floor,
                            is_virt=is_virt,
                        )
                        reb["piece"] = {
                            k: _pc[k] for k in ("n_tight", "demand_mm3", "wall_s")
                        }
                    elif cfg.piece_rebalance and room_floor_req is not None:
                        log(
                            "piece transfer (round caliber): FORBIDDEN — no concession under physical room targets (thin recipients +0.0168 / donors 81.68 % volume −0.0154 ⇒ all flatten, ψ 2.90 %→4.04 %); concession leaves the main path"
                        )
                    tgt, rb = _rebalance_targets(
                        tgt,
                        fv,
                        floor=floor_solve,
                        domain_volume=float(dom["volume"]),
                        is_virt=is_virt,
                        prune_ratio=float(cfg.auto_prune),
                        cap_ratio=float(cfg.shell_cap_ratio),
                        piece_cap=_piece_cap,
                        floor_req=room_floor_req,
                    )
                    reb["n_capped"] += rb["n_capped"]
                    reb["n_infeasible"] = max(reb["n_infeasible"], rb["n_infeasible"])
                    for _k in (
                        "n_tight",
                        "n_raised",
                        "handover_mm3",
                        "handover_shortfall_mm3",
                        "gain_max",
                    ):
                        if _k in rb:
                            reb[_k] = rb[_k]
                    log(
                        f"target rebalance (round {rnd + 1}): {rb['n_capped']} cells clamped to their reachable volume, none dropped; {rb['n_infeasible']} cannot hold solid+shell"
                    )
                    prev_rms = (
                        float(rounds[-2]["rms"]) if len(rounds) >= 2 else float("inf")
                    )
                    improved = rms < prev_rms * (1.0 - float(cfg.stall_rtol))
                    if not np.array_equal(tgt, tgt_before) or improved:
                        stage_targets.clear()
                        best_res, best_rms = (None, float("inf"))
                        continue
                    solver_stop = {
                        "reason": "round_stall",
                        "round": int(rnd),
                        "n_dead_cells": int(dead.size),
                        "policy": str(cfg.dead_cell_policy),
                        "rms": float(rms),
                        "prev_rms": float(prev_rms),
                        "stall_rtol": float(cfg.stall_rtol),
                        "target_changed": False,
                    }
                    log(
                        f"solve stopped after round {rnd}: the between-round repair returned the same target vector (bit-identical) and the round improved the rms by {100.0 * (1.0 - rms / max(prev_rms, 1e-300)):.3f} % (< --stall-rtol {cfg.stall_rtol:g}), so the remaining {n_rounds - rnd - 1} round(s) would re-solve the same problem"
                    )
                    break
                log(
                    f"auto-prune {n} starved cells (final/target <= {cfg.auto_prune:g}, min {ratio.min():.3g})"
                )
                keep = ratio > float(cfg.auto_prune)
                pts, rad, tgt, w = (pts[keep], rad[keep], tgt[keep], w[keep])
                floor = floor[keep]
                tgt_table = tgt_table[keep]
                fine_ids = fine_ids[keep]
                if is_virt.size:
                    is_virt = is_virt[keep]
                tgt = tgt * (dom["volume"] / tgt.sum())
                n_drop += n
                stage_targets.clear()
                best_res, best_rms = (None, float("inf"))
                log(f"retargeted: {len(pts)} seeds, sum {tgt.sum():.4f}")
                continue
        _prev_rms = float(rounds[-2]["rms"]) if rnd > 0 else float("inf")
        if _round_progress_stalled(_prev_rms, rms, float(cfg.stall_rtol)):
            log(
                f"restart made no progress (rms {_prev_rms:.3e} -> {rms:.3e}, {100.0 * (1.0 - rms / max(_prev_rms, 1e-300)):.4f}% < --stall-rtol {cfg.stall_rtol:g}) — stopping"
            )
            break
        if cfg.max_seconds > 0 and time.time() - t_solve > cfg.max_seconds:
            log("wall-clock cap reached — stopping")
            break
    res = best_res
    solve_s = time.time() - t_solve
    cfg.report_extra["line_search_gate_rejections"] = dict(gate_totals)
    cfg.report_extra["stage_stats"] = list(stage_totals)
    cfg.report_extra["stage_eval_budget_hits"] = int(stage_budget_hits)
    cfg.report_extra["max_stage_evals"] = int(stage_budget_cap)
    cfg.report_extra["n_evals_solver_best_round"] = int(
        dict(res.metadata or {}).get("n_evals") or 0
    )
    if stage_totals:
        log(
            "stage telemetry (round:stage iters/evals): "
            + " ".join(
                (
                    f"{s.get('round', 0)}:{s['stage']} {s['iters']}/{s['evals']}"
                    for s in stage_totals
                )
            )
            + f"  [budget {(stage_budget_cap if stage_budget_cap > 0 else 'off')}, spent {stage_budget_hits} stage(s)]"
        )
    _dead_best = dead_cells(
        res.final_snapshot.volumes, tgt, tol_mm3=float(cfg.dead_vol_mm3)
    )
    if _dead_best.size:
        _rms_best = float(
            np.sqrt((((res.final_snapshot.volumes - tgt) / tgt) ** 2).mean())
        )
        _dinfo = dead_stop(
            _rms_best,
            _dead_best,
            _dead_best,
            n_cells=len(tgt),
            round_index=1,
            policy="explained",
            factor=float(cfg.dead_residual_factor),
        )[1]
        cfg.report_extra["dead_cells"] = {
            "policy": str(cfg.dead_cell_policy),
            "tol_mm3": float(cfg.dead_vol_mm3),
            "n": int(_dead_best.size),
            "residual_factor": float(_dinfo["explained_factor"]),
            "floor_rms": float(_dinfo["floor_rms"]),
            "residual_explained": bool(_dinfo["explained_ok"]),
            "cells": [
                {
                    "cell": int(k),
                    "fine_id": int(fine_ids[k])
                    if fine_ids.size > int(k) and int(fine_ids[k]) >= 0
                    else None,
                    "target_mm3": float(tgt[k]),
                    "actual_mm3": float(res.final_snapshot.volumes[int(k)]),
                    "floor_mm3": float(floor[k]),
                }
                for k in _dead_best[:20]
            ],
        }
    if solver_stop is not None:
        cfg.report_extra["dead_kicks"] = {
            "enabled": bool(float(cfg.dead_cell_kick) > 0.0),
            "max_expand_steps": float(cfg.dead_cell_kick),
            "n_kicks": sum((1 for k in kick_log if k["reachable"])),
            "n_unreachable": sum((1 for k in kick_log if not k["reachable"])),
            "kicks": kick_log[:20],
        }
        cfg.report_extra["solver_stop"] = dict(solver_stop) | {
            "status": str(res.status),
            "reason_solver": str(res.reason),
            "rounds_run": int(len(rounds)),
            "rounds_allowed": int(n_rounds),
        }
    return SolveLoopResult(
        res=res,
        pts=pts,
        rad=rad,
        tgt=tgt,
        fine_ids=fine_ids,
        is_virt=is_virt,
        floor=floor,
        tgt_table=tgt_table,
        n_drop=n_drop,
        fv=fv,
        rounds=rounds,
        solve_s=solve_s,
        solver_stop=solver_stop,
    )


def dead_cells(
    free_volume: np.ndarray, target: np.ndarray, *, tol_mm3: float = 0.0
) -> np.ndarray:
    fv = np.asarray(free_volume, dtype=float)
    tv = np.asarray(target, dtype=float)
    idx = np.flatnonzero((fv <= float(tol_mm3)) & (tv > 0.0))
    if idx.size > 1:
        idx = idx[np.argsort(-tv[idx])]
    return idx


def dead_stop(
    rms: float,
    dead: np.ndarray,
    prev_dead: np.ndarray,
    *,
    n_cells: int,
    round_index: int,
    policy: str = "explained",
    factor: float = 1.2,
) -> tuple[bool, dict]:
    dead = np.asarray(dead, dtype=np.int64).ravel()
    prev = np.asarray(prev_dead, dtype=np.int64).ravel()
    info: dict = {
        "n_dead": int(dead.size),
        "n_carried": 0,
        "floor_rms": None,
        "explained_factor": None,
        "explained_ok": False,
        "persisted": False,
    }
    if dead.size == 0:
        return (False, info)
    floor_rms = float(np.sqrt(dead.size / max(int(n_cells), 1)))
    carried = np.isin(dead, prev) if prev.size else np.zeros(dead.size, dtype=bool)
    info |= {
        "floor_rms": floor_rms,
        "explained_factor": float(rms) / max(floor_rms, 1e-300),
        "explained_ok": bool(float(rms) <= float(factor) * floor_rms),
        "n_carried": int(carried.sum()),
        "persisted": bool(prev.size and bool(carried.all())),
    }
    pol = str(policy)
    if pol == "continue":
        return (False, info)
    if pol == "stop":
        return (True, info)
    return (
        bool(int(round_index) >= 1 and info["persisted"] and info["explained_ok"]),
        info,
    )


def _cell_tag(k: int, fine_ids: np.ndarray, is_virt: np.ndarray) -> str:
    k = int(k)
    if is_virt.size and k < len(is_virt) and bool(is_virt[k]):
        return f"virtual {k}"
    if fine_ids.size and k < len(fine_ids) and (int(fine_ids[k]) >= 0):
        return f"fine_id {int(fine_ids[k])}"
    return f"cell {k}"


def _round_progress_stalled(prev_rms: float, rms: float, rtol: float) -> bool:
    if not np.isfinite(prev_rms):
        return False
    return rms > float(prev_rms) * (1.0 - float(rtol))


def _kick_dead_cells(
    w: np.ndarray,
    pts: np.ndarray,
    tgt: np.ndarray,
    dead: np.ndarray,
    *,
    obstacles,
    box: float,
    fine_ids: np.ndarray,
    is_virt: np.ndarray,
    max_expand: float = 1024.0,
    probe=None,
) -> tuple[np.ndarray, list[dict], object]:
    from laguerre_core.free_domain import LocalProbe
    from laguerre_core.free_domain._local_cell import kink_kick

    out = np.asarray(w, dtype=float).copy()
    probe = (
        LocalProbe(pts, out, obstacles, box)
        if probe is None
        else probe.with_weights(out)
    )
    kicks: list[dict] = []
    for k in np.asarray(dead, dtype=np.int64):
        i = int(k)
        step = float(probe.step(i))
        kr = kink_kick(probe, i, float(tgt[i]), max_expand=float(max_expand))
        kicks.append(
            {
                "cell": i,
                "tag": _cell_tag(i, fine_ids, is_virt),
                "target": float(tgt[i]),
                "reachable": bool(kr.reachable),
                "dw": float(kr.dw),
                "dw_steps": float(kr.dw / step) if step > 0 else 0.0,
                "free_after_kick": float(kr.free_at_dw),
                "n_probe": int(kr.n_probe),
            }
        )
        if kr.reachable:
            out[i] += kr.dw
    return (out, kicks, probe)


def _piece_capacity_on_round(
    cfg,
    pts: np.ndarray,
    weights: np.ndarray,
    obs,
    *,
    floor: np.ndarray,
    is_virt: np.ndarray,
) -> tuple[np.ndarray, dict]:
    import time
    from laguerre_core.free_domain._carve import icosphere
    from laguerre_core.free_domain._fine_delivery import (
        attach_omega_constraints,
        build_rooms,
        piece_ratio,
        room_free_volumes,
        sphere_faces,
    )

    w = np.asarray(weights, float)
    if not np.any(w):
        raise SystemExit(
            "_piece_capacity_on_round received **zero weights**: the unweighted-graph capacity convention is invalid (room median is 2.225× the target, demand differs by more than 30×). Capacity must be measured on the solved graph."
        )
    t0 = time.time()
    dirs, faces = icosphere(int(cfg.piece_subdiv))
    rooms = build_rooms(pts, w, box=float(cfg.box))
    if obs is not None:
        rooms = attach_omega_constraints(rooms, obs, log=log)
    sfaces = sphere_faces(dirs)
    free = room_free_volumes(rooms, dirs, faces)
    ratio, star, rep = piece_ratio(
        rooms, free_volume=free, dirs=dirs, faces=faces, sphere_faces=sfaces, log=None
    )
    cap = np.where(np.asarray(is_virt, bool), np.inf, star)
    fl = np.asarray(floor, float)
    rep = {
        **rep,
        "n_tight": int((cap < fl).sum()),
        "demand_mm3": float(np.maximum(fl - cap, 0.0).sum()),
        "wall_s": time.time() - t0,
        "subdiv": int(cfg.piece_subdiv),
        "caliber": "cap = V_piece = star (this graph's convention); free_volume from the same graph",
    }
    log(
        f"  piece capacity (round caliber): {rep['n_tight']} cells hold less than their solid in the convex piece (demand {rep['demand_mm3']:.3f} mm³); ratio p01 {rep['ratio_p01']:.4f} / min {rep['ratio_min']:.4f}; {rep['wall_s']:.0f}s"
    )
    return (cap, rep)


def _rebalance_targets(
    tgt: np.ndarray,
    base: np.ndarray,
    *,
    floor: np.ndarray,
    domain_volume: float,
    is_virt: np.ndarray | None = None,
    prune_ratio: float = 0.02,
    cap_ratio: float = 1.0,
    piece_cap: np.ndarray | None = None,
    piece_margin: float = 0.0,
    max_target_gain: float = 4.0,
    floor_req: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    tgt = np.asarray(tgt, dtype=float).copy()
    base = np.asarray(base, dtype=float)
    floor = np.asarray(floor, dtype=float)
    virt = (
        np.zeros(len(tgt), dtype=bool)
        if is_virt is None
        else np.asarray(is_virt, dtype=bool)
    )
    if len(virt) != len(tgt):
        virt = np.zeros(len(tgt), dtype=bool)
    if floor.sum() > float(domain_volume) * (1.0 + 1e-09):
        raise SystemExit(
            f"reserved shells do not fit: sum floor {floor.sum():.1f} > |Omega'| {float(domain_volume):.1f} mm^3. Shrink --shell-mm or the solids fraction."
        )
    starved = base < float(prune_ratio) * np.maximum(tgt, floor)
    n_cap = int(starved.sum())
    tgt = np.maximum(tgt, floor)
    if n_cap:
        capped = np.maximum(floor, base * float(cap_ratio))
        tgt = np.where(starved, capped, tgt)
    n_infeasible = int((starved & (base * float(cap_ratio) < floor)).sum())
    chan = {
        "n_tight": 0,
        "handover_mm3": 0.0,
        "handover_shortfall_mm3": 0.0,
        "gain_max": 1.0,
    }
    if piece_cap is not None:
        cap = np.asarray(piece_cap, float)
        need = floor * (1.0 + float(piece_margin))
        tight = cap < need
        chan["n_tight"] = int(tight.sum())
        if chan["n_tight"]:
            gain = np.ones(len(tgt))
            ok = tight & (cap > 0.0)
            gain[ok] = np.minimum(need[ok] / cap[ok], float(max_target_gain))
            chan["gain_max"] = float(gain.max())
            want = tgt * gain - tgt
            want = np.where(tight, np.maximum(want, 0.0), 0.0)
            lo = floor if floor_req is None else np.asarray(floor_req, float)
            donors = ~tight & (tgt > lo)
            pool = float((tgt[donors] - lo[donors]).sum())
            ask = float(want.sum())
            take = min(ask, pool)
            if take > 0.0:
                surplus = np.where(donors, tgt - lo, 0.0)
                tgt = tgt - take * surplus / pool
                tgt = np.maximum(tgt, floor)
                tgt = tgt + want * (take / ask if ask > 0 else 0.0)
            chan["handover_mm3"] = float(take)
            chan["handover_shortfall_mm3"] = float(max(0.0, ask - take))
            chan["n_raised"] = int((want > 0).sum())
    extra = tgt - floor
    resid = float(domain_volume) - float(floor.sum())
    if extra.sum() > 0.0:
        extra *= resid / float(extra.sum())
    elif resid > 0.0:
        extra = np.full(len(tgt), resid / len(tgt))
    tgt = floor + extra
    return (
        tgt,
        {
            "n_capped": n_cap,
            "n_infeasible": n_infeasible,
            "floor_sum": float(floor.sum()),
            "floor_fraction": float(floor.sum()) / float(domain_volume),
            **chan,
        },
    )


def _solver_config(cfg: SolveConfig) -> AlexandrovWeightSolveConfig:
    _new_gate = str(getattr(cfg, "max_rel_gate", "legacy")) == "new"
    return AlexandrovWeightSolveConfig(
        continuation_steps=int(cfg.stages),
        continuation_fraction_power=float(cfg.stage_power),
        continuation_mode=str(cfg.cont_mode),
        max_stage_iter=int(cfg.max_stage_iter),
        linear_solver=str(cfg.lin),
        rms_rel_tolerance=float(cfg.stop_rms),
        max_abs_rel_tolerance=float(cfg.max_rel_tol),
        absolute_volume_tolerance=float(cfg.abs_vol_tol),
        max_rel_abs_floor_mm3=float(_max_rel_gate.ABS_FLOOR_MM3) if _new_gate else 0.0,
        aggregate_rel_tolerance=float(_max_rel_gate.AGG_REL_MAX) if _new_gate else 0.0,
        stall_patience=int(cfg.stall_patience),
        stall_rtol=float(cfg.stall_rtol),
        stall_stages=int(cfg.stall_stages),
        max_stage_evals=int(cfg.max_stage_evals),
        stage_eval_budget_ratio=float(cfg.stage_eval_budget_ratio),
        progressive_line_search=True,
        continuation_steps_auto=False,
        damping_max=float(cfg.damping_max),
        damping_growth=float(cfg.damping_growth),
        damping_initial=float(cfg.damping_initial),
        damping_min=float(cfg.damping_min),
        damping_floor_rel=float(cfg.damping_floor_rel),
        damping_mode=str(cfg.damping_mode),
        zero_volume_tolerance=float(cfg.dead_vol_mm3),
        zero_cell_increase_limit=None
        if cfg.zero_cell_gate is None
        else float(cfg.zero_cell_gate),
        missing_cell_starved_ratio=float(
            getattr(cfg, "missing_cell_starved_ratio", 0.0)
        ),
        missing_cell_absolute_slack=int(getattr(cfg, "missing_cell_slack", 0)),
    )


def _trace_solver(a: SolveConfig, t_eval0: float) -> None:
    from laguerre_core.alexandrov import solver as solver_mod

    _orig_step = solver_mod._solve_weight_step
    _orig_ls = solver_mod.run_alexandrov_line_search
    _orig_interp = solver_mod._interpolate_stage_target
    _n = {"step": 0}

    def _t_interp(**kw):
        t_s = _orig_interp(**kw)
        log(
            f"  [stage {kw['fraction']:.4f}] base min={np.min(kw['base']):.4g} zeros={int((np.asarray(kw['base']) <= 0).sum())} | T min={t_s.min():.4g} n<1e-6={int((t_s < 1e-06).sum())} n<1e-4={int((t_s < 0.0001).sum())}"
        )
        return t_s

    def _t_step(**kw):
        dw, pred = _orig_step(**kw)
        _n["step"] += 1
        r = np.asarray(kw["residual"], dtype=float)
        log(
            f"  [step {_n['step']}] dmp={kw['damping']:.3g} |r|={np.linalg.norm(r):.4g} |dw|={np.linalg.norm(dw):.4g} pred={pred:.4g}"
        )
        return (dw, pred)

    def _t_ls(**kw):
        out = _orig_ls(**kw)
        log(
            f"    LS accepted={out.get('accepted')} scale={out.get('scale')} reason={out.get('reason')}"
        )
        for h in out.get("ls_history", [])[:4]:
            log(f"       {h}")
        if not out.get("accepted"):
            snap = kw["current_snapshot"]
            t_s = np.asarray(kw["stage_target"], dtype=float)
            rel = (snap.volumes - t_s) / np.maximum(np.abs(t_s), 1e-15)
            o = np.argsort(-np.abs(rel))[:3]
            log(
                f"       worst current cells: {[(int(i), float(rel[i]), float(snap.volumes[i]), float(t_s[i])) for i in o]}"
            )
        return out

    solver_mod._solve_weight_step = _t_step
    solver_mod.run_alexandrov_line_search = _t_ls
    solver_mod._interpolate_stage_target = _t_interp
