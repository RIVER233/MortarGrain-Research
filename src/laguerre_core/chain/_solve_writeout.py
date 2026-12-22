from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.free_domain._solve_artifact import assert_floor_pair, floor_keys
from laguerre_core.chain import _max_rel_gate
from laguerre_core.chain._script_log import log
from laguerre_core.chain._solve_loop import SolveLoopResult
from laguerre_core.chain._solve_seeding import SeedGeometry


def write_solve_artifacts(
    cfg,
    seed: SeedGeometry,
    loop: SolveLoopResult,
    *,
    out: Path,
    run: Path,
    tess,
    plan,
    base0,
    room_floor_req,
    floor_solve: np.ndarray,
    target_basis: str,
    reb: dict,
    t_start: float,
) -> dict:
    pts, rad, tgt = (loop.pts, loop.rad, loop.tgt)
    fine_ids, is_virt, n_drop = (loop.fine_ids, loop.is_virt, loop.n_drop)
    floor, tgt_table = (loop.floor, loop.tgt_table)
    res, rounds, solve_s, solver_stop = (
        loop.res,
        loop.rounds,
        loop.solve_s,
        loop.solver_stop,
    )
    dom, obs, obs_tex, placed, scale = (
        seed.dom,
        seed.obs,
        seed.obs_tex,
        seed.placed,
        seed.scale,
    )
    rel = np.abs(res.final_snapshot.volumes - tgt) / tgt
    log(
        f"solve done {res.status}/{res.reason} in {solve_s:.0f}s  rms={np.sqrt((rel**2).mean()):.4f} max={rel.max():.3f}  iters={len(res.iterations)}  evals={tess.n_evals} ({(tess.wall_tess_s + tess.wall_clip_s) / max(tess.n_evals, 1):.2f}s/eval)"
        + (
            f"  [stopped early: {solver_stop['reason']}, {solver_stop['n_dead_cells']} dead cell(s)]"
            if solver_stop
            else ""
        )
        + (
            f"  [geometry: {tess.n_tess_retries} discarded tessellation(s), worst ledger gap {tess.worst_discarded_gap_rel:.1e} rel]"
            if tess.n_tess_retries
            else ""
        )
    )
    cells, clip = tess.evaluate(pts, res.final_weights, dom)
    from laguerre_core.tessellation.tessellation_backend import (
        _load_geogram_compute_cells_arrays,
    )

    arr = _load_geogram_compute_cells_arrays()(
        np.ascontiguousarray(pts),
        np.ascontiguousarray(res.final_weights),
        {k: v for k, v in dom.items() if k != "volume"},
    )
    vptr = np.asarray(arr["vert_ptrs"], dtype=np.int64)
    vv = np.asarray(arr["verts"], dtype=float)
    fptr = np.asarray(arr["face_ptrs"], dtype=np.int64)
    fadj = np.asarray(arr["face_adjacent"], dtype=np.int64)
    fvp = np.asarray(arr["face_vert_ptrs"], dtype=np.int64)
    fv = np.asarray(arr["face_verts"], dtype=np.int64)
    free_v = np.zeros(len(pts))
    free_v[np.asarray([c.id for c in cells], dtype=np.int64)] = clip.free_volume
    hull_fields = {}
    if placed.hulls is not None:
        from laguerre_core.free_domain._polytope import pack_meshes

        if obs.poly_vptr is not None:
            _pv = np.asarray(obs.poly_vptr, dtype=np.int64)
            arr_m = {
                "poly_vptr": _pv,
                "poly_verts": np.asarray(obs.poly_verts, dtype=float)
                * np.repeat(np.asarray(obs.semi, dtype=float), np.diff(_pv), axis=0),
                "poly_fptr": np.asarray(obs.poly_fptr, dtype=np.int64),
                "poly_faces": np.asarray(obs.poly_faces, dtype=np.int64),
            }
        else:
            arr_m = pack_meshes(
                [
                    (float(cfg.obstacle_inflate) * h.vertices, h.faces)
                    for h in placed.hulls
                ]
            )
        hull_fields = {
            "hull_vptr": arr_m["poly_vptr"],
            "hull_verts": arr_m["poly_verts"],
            "hull_fptr": arr_m["poly_fptr"],
            "hull_faces": arr_m["poly_faces"],
            "hull_volume": np.array([float(h.volume) for h in placed.hulls]),
            "hull_alpha": float(cfg.obstacle_inflate),
            "hull_ratio": np.array(
                [float(h.envelope_ratio_required) for h in placed.hulls]
            ),
            "hull_envelope": np.asarray(obs.poly_envelope, dtype=float),
            "hull_sphericity": np.array([float(h.sphericity) for h in placed.hulls]),
        }
    if placed.hulls:
        _srad = [h.target.get("surface_radii") for h in placed.hulls]
        if all((v is not None for v in _srad)):
            hull_fields["surface_radii"] = np.asarray(_srad, dtype=float)
            hull_fields["surface_dirs"] = np.asarray(
                placed.hulls[0].target["surface_dirs"], dtype=float
            )
            hull_fields["surface_offset"] = np.asarray(
                [h.target["surface_offset"] for h in placed.hulls], dtype=float
            )
            log(
                f"surface: persisted measured particle surface for {len(_srad)} particles x {hull_fields['surface_dirs'].shape[0]} directions; carve delivers the true surface from it"
            )
    hull_fields["hull_source"] = np.array([str(cfg.hull_source)])
    assert_floor_pair(floor_solve, floor, np.asarray(fine_ids, dtype=np.int64) >= 0)
    np.savez(
        out / "result.npz",
        points=pts,
        weights=res.final_weights,
        target=tgt,
        radii=rad,
        target_table=tgt_table,
        target_basis=np.array(target_basis),
        **floor_keys(floor_solve, floor),
        **{}
        if room_floor_req is None
        else {
            "target_floor_req": room_floor_req,
            **(
                {}
                if plan.get("eta_hat") is None
                else {"target_eta_hat": np.asarray(plan["eta_hat"], float)}
            ),
            "target_base_unweighted": np.asarray(base0, float),
        },
        diameters=2.0 * rad,
        free_volume=free_v,
        cell_ids=np.asarray([c.id for c in cells]),
        cell_vert_ptr=vptr,
        cell_verts=vv,
        face_ptr=fptr,
        face_adjacent=fadj,
        face_free_area=clip.face_free_area,
        face_vert_ptr=fvp,
        face_verts=fv,
        body_center=obs.center,
        body_rot=obs.rot,
        body_semi=obs.semi,
        body_semi_bare=placed.bare_semi,
        **{}
        if placed.film_mm is None
        else {"film_thickness_mm": np.asarray(placed.film_mm, float)},
        body_volume=obs_tex.volume,
        obstacle_shape=cfg.obstacle_shape,
        hull_vertices=cfg.hull_vertices,
        hull_placement=cfg.hull_placement,
        box_mode=np.array([str(cfg.box_mode)]),
        hull_n_dirs=cfg.hull_n_dirs,
        hull_exact_cert=cfg.hull_exact_cert,
        fine_ids=fine_ids,
        is_virtual=is_virt,
        **hull_fields,
    )
    bare_vol = 4.0 / 3.0 * np.pi * np.prod(placed.bare_semi, axis=1)
    report = {
        "n_bodies": int(obs.n),
        "body_volume": float(bare_vol.sum()),
        "body_volume_fraction": float(bare_vol.sum() / cfg.box**3),
        "obstacle_inflate": float(cfg.obstacle_inflate),
        "obstacle_shape": str(cfg.obstacle_shape),
        "hull_vertices": int(cfg.hull_vertices),
        "n_polytope_bodies": int(obs.n_poly),
        "obstacle_volume": float(obs_tex.volume.sum()),
        "exclude_volume": float(obs.volume.sum()),
        "exclude_volume_fraction": float(obs.volume.sum() / cfg.box**3),
        "obstacle_volume_fraction": float(obs.volume.sum() / cfg.box**3),
        "n_fine": int(len(pts) - int(is_virt.sum())),
        "n_virtual": int(is_virt.sum()),
        "omega_volume": float(cfg.box**3),
        "omega_free": float(dom["volume"]),
        "target_sum": float(tgt.sum()),
        "target_basis": str(target_basis),
        "target_table_sum": float(tgt_table.sum()),
        "target_table_drift_pct_median": float(
            np.median(np.abs(tgt - tgt_table) / np.maximum(tgt_table, 1e-30)) * 100.0
        ),
        "n_target_at_floor": int((tgt <= floor_solve * (1.0 + 1e-09)).sum()),
        "target_scale": float(scale),
        "n_pruned": int(n_drop),
        "n_target_capped": int(reb["n_capped"]),
        "n_shell_infeasible": int(reb["n_infeasible"]),
        "starved_repair": reb.get("starved_repair"),
        "starved_swap": reb.get("starved_swap"),
        "piece_rebalance": {
            k: reb[k]
            for k in (
                "piece",
                "n_tight",
                "n_raised",
                "handover_mm3",
                "handover_shortfall_mm3",
                "gain_max",
            )
            if k in reb
        }
        or None,
        "shell_mm": float(cfg.shell_mm) if cfg.shell_floor else 0.0,
        "shell_floor_fraction": float(floor.sum()) / float(dom["volume"])
        if len(floor)
        else 0.0,
        "status": str(res.status),
        "reason": str(res.reason),
        "rms_rel": float(np.sqrt((rel**2).mean())),
        "max_rel": float(rel.max()),
        "p95_rel": float(np.percentile(rel, 95)),
        "missing_cells": int(len(res.final_snapshot.missing_cell_ids)),
        "iters": int(len(res.iterations)),
        "iters_total": int(sum((int(r["iters"]) for r in rounds))),
        "rounds": rounds,
        "solve_s": float(solve_s),
        "wall_s": float(time.time() - t_start),
        "geometry": tess.report(),
        "ledger_rel": float(clip.free_volume.sum() / dom["volume"] - 1.0),
        "history": [
            {
                "stage": int(r.stage),
                "it": int(r.iteration),
                "rms_before": float(r.rms_rel_error_before),
                "rms_after": float(r.rms_rel_error_after),
                "scale": float(r.accepted_scale),
                "damping": float(r.damping),
                "rho": float(r.rho),
                "reason": str(r.reason),
            }
            for r in res.iterations
        ],
    }
    report["lineage"] = write_per_particle_csv(
        out,
        tag=out.name,
        cell_ids=np.asarray([c.id for c in cells], dtype=np.int64),
        fine_ids=fine_ids,
        is_virtual=is_virt,
        radii=rad,
        target_table=tgt_table,
        target_solved=tgt,
        floor=floor,
        free_volume=free_v,
        design_csv=run / "csv" / f"{run.name}_per_particle.csv",
        target_basis=target_basis,
    )
    if placed.extra:
        report.update(placed.extra)
    report.update(cfg.report_extra)
    report["max_rel_gate"] = _max_rel_gate.check(
        target=tgt,
        actual=free_v,
        diameters=2.0 * np.asarray(rad, dtype=float),
        particle_ids=np.asarray(fine_ids, dtype=np.int64),
        is_virtual=np.asarray(is_virt, dtype=bool),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    log(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    return report


def write_per_particle_csv(
    out_dir,
    *,
    tag: str,
    cell_ids: np.ndarray,
    fine_ids: np.ndarray,
    is_virtual: np.ndarray,
    radii: np.ndarray,
    target_table: np.ndarray,
    target_solved: np.ndarray,
    floor: np.ndarray,
    free_volume: np.ndarray,
    design_csv=None,
    target_basis: str = "table",
    dry_run: bool = False,
) -> dict:
    out_dir = Path(out_dir)
    csv_dir = out_dir / "csv"
    if not dry_run:
        csv_dir.mkdir(parents=True, exist_ok=True)
    path = csv_dir / f"{tag}_per_particle.csv"
    radii = np.asarray(radii, dtype=float)
    cell_ids = np.asarray(cell_ids, dtype=np.int64)
    fine_ids = np.asarray(fine_ids, dtype=np.int64)
    virt = (
        np.asarray(is_virtual, dtype=bool)
        if np.asarray(is_virtual).size == len(radii)
        else np.zeros(len(radii), dtype=bool)
    )
    target_table = np.asarray(target_table, dtype=float)
    target_solved = np.asarray(target_solved, dtype=float)
    floor = np.asarray(floor, dtype=float)
    free_volume = np.asarray(free_volume, dtype=float)
    n = len(radii)
    for name, arr in (
        ("target_table", target_table),
        ("target_solved", target_solved),
        ("floor", floor),
        ("free_volume", free_volume),
    ):
        if len(arr) != n:
            raise ValueError(f"{name} has {len(arr)} entries for {n} cells")
    n_ids = len(fine_ids)
    lineage_available = n_ids == n
    if not lineage_available:
        fine_ids = np.full(n, -1, dtype=np.int64)
    design = None
    design_pos = None
    if design_csv is not None and Path(design_csv).exists():
        design = pd.read_csv(design_csv)
        g = np.asarray(design["global_particle_idx"], dtype=np.int64)
        if np.array_equal(g, np.arange(len(g))):
            design_pos = None
        else:
            design_pos = np.full(int(g.max()) + 1 if len(g) else 0, -1, dtype=np.int64)
            design_pos[g] = np.arange(len(g))

    def _design_row(gid: int):
        if design is None or gid < 0:
            return None
        if design_pos is None:
            return design.iloc[gid] if gid < len(design) else None
        return (
            design.iloc[int(design_pos[gid])]
            if gid < len(design_pos) and design_pos[gid] >= 0
            else None
        )

    rows: list[dict] = []
    dev_diam: list[float] = []
    missing_design = 0
    for k in np.flatnonzero(~virt):
        gid = int(fine_ids[k])
        tt, ts, fv = (
            float(target_table[k]),
            float(target_solved[k]),
            float(free_volume[k]),
        )
        row = {
            "cell_index": int(cell_ids[k]),
            "global_particle_idx": gid,
            "target_diameter": float("nan"),
            "bare_target_volume": float("nan"),
            "bare_equivalent_diameter": float("nan"),
            "solver_cell_target_volume": tt,
            "converged_cell_target_volume": ts,
            "solver_cell_actual_volume": fv,
            "solver_cell_volume_rel_error_pct": float(
                abs(fv - ts) / max(ts, 1e-30) * 100.0
            ),
            "target_basis_drift_pct": float(abs(ts - tt) / max(tt, 1e-30) * 100.0),
            "floor_volume": float(floor[k]),
            "at_floor": bool(ts <= float(floor[k]) * (1.0 + 1e-09)),
            "target_basis": target_basis,
        }
        d = _design_row(gid)
        if d is None:
            missing_design += 1
        else:
            row["target_diameter"] = float(d["target_diameter"])
            row["bare_target_volume"] = float(d["bare_target_volume"])
            row["bare_equivalent_diameter"] = float(d["bare_equivalent_diameter"])
            d_ref = float(d["bare_equivalent_diameter"])
            if d_ref > 0.0:
                dev_diam.append(abs(2.0 * float(radii[k]) - d_ref) / d_ref)
        rows.append(row)
    if rows:
        if dry_run:
            path_used = None
        else:
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            path_used = str(path)
    real = ~virt
    tt_r, ts_r = (target_table[real], target_solved[real])
    drift = np.abs(ts_r - tt_r) / np.maximum(tt_r, 1e-30)
    resid = np.abs(free_volume[real] - ts_r) / np.maximum(ts_r, 1e-30)
    info = {
        "csv": path_used,
        "written": not dry_run,
        "n_rows": len(rows),
        "n_cells_excluded": int(virt.sum()),
        "target_basis": str(target_basis),
        "cell_index_definition": "solve cell order == order of points/target/radii in result.npz",
        "cell_id_order_identity": bool(
            len(cell_ids) == n and np.array_equal(cell_ids, np.arange(n))
        ),
        "global_particle_idx_definition": "production checkpoint slot / per-particle CSV row the particle was seeded from (fine_ids)",
        "table_target_sum_mm3": float(tt_r.sum()),
        "solved_target_sum_mm3": float(ts_r.sum()),
        "basis_drift_pct": {
            "median": float(np.median(drift) * 100.0),
            "p95": float(np.percentile(drift, 95) * 100.0),
            "max": float(drift.max() * 100.0),
            "n_gt_1pct": int((drift > 0.01).sum()),
        },
        "solver_residual_pct": {
            "rms": float(np.sqrt((resid**2).mean()) * 100.0),
            "max": float(resid.max() * 100.0),
        },
        "n_at_floor": int((ts_r <= floor[real] * (1.0 + 1e-09)).sum()),
        "lineage_check": {
            "rule": "2 * radii[cell] == design bare_equivalent_diameter[global_particle_idx]",
            "fine_ids_available": bool(lineage_available),
            "n_checked": len(dev_diam),
            "n_missing_design_row": int(missing_design),
            "max_rel_dev": float(max(dev_diam)) if dev_diam else float("nan"),
            "passed": bool(
                dev_diam
                and max(dev_diam) < 0.001
                and (not missing_design)
                and lineage_available
            ),
            "note": ""
            if lineage_available
            else f"fine_ids has {n_ids} entries for {n} cells: the volume columns stand, the design lineage does not",
        },
    }
    log(
        f"{('[dry run] ' if dry_run else '')}per-particle CSV: {path} ({len(rows)} rows)  target basis={target_basis}  table {info['table_target_sum_mm3']:.3f} -> solved {info['solved_target_sum_mm3']:.3f} mm^3 (drift median {info['basis_drift_pct']['median']:.1f}%, {info['n_at_floor']} cells at their floor)  lineage: {info['lineage_check']['n_checked']} rows checked, max dev {info['lineage_check']['max_rel_dev']:.2e}"
    )
    return info
