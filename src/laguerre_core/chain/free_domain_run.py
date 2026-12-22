from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import argparse
import logging
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.alexandrov import estimate_initial_weights
from laguerre_core.free_domain._alexandrov_bridge import FreeDomainTessellation
from laguerre_core.free_domain._place import body_violations
from laguerre_core.chain._script_log import log
from laguerre_core.chain._solve_cli import SolveConfig
from laguerre_core.chain._solve_loop import _rebalance_targets, run_solve_rounds
from laguerre_core.chain._solve_seeding import seed_sites
from laguerre_core.chain._solve_targets import plan_room_targets
from laguerre_core.chain._solve_writeout import write_solve_artifacts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)


def map_hot_weights(
    src, points: np.ndarray, fine_ids: np.ndarray, *, max_shift_ratio: float = 0.02
) -> tuple[np.ndarray, np.ndarray, dict]:
    from scipy.spatial import cKDTree

    z = np.load(src, allow_pickle=True)
    p_src = np.asarray(z["points"], dtype=float)
    w_src = np.asarray(z["weights"], dtype=float)
    ids_src = (
        np.asarray(z["fine_ids"], dtype=np.int64) if "fine_ids" in z.files else None
    )
    if ids_src is None and "weights" in z.files and (len(w_src) == len(p_src)):
        ids_src = np.arange(len(p_src), dtype=np.int64)
    w = np.full(len(points), np.nan)
    matched = np.zeros(len(points), dtype=bool)
    stats = {
        "donor": str(src),
        "n_donor": int(len(p_src)),
        "by_id": 0,
        "by_nn": 0,
        "far_nn": 0,
    }
    if ids_src is not None and len(ids_src) == len(p_src):
        table = {int(i): k for k, i in enumerate(ids_src) if i >= 0}
        for k, i in enumerate(np.asarray(fine_ids, dtype=np.int64)):
            j = table.get(int(i))
            if j is not None:
                w[k] = w_src[j]
                matched[k] = True
        stats["by_id"] = int(matched.sum())
    missing = ~matched
    if missing.any():
        spacing = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
        dist, j = cKDTree(p_src).query(points[missing], k=1)
        w[missing] = w_src[j]
        matched[missing] = dist <= max_shift_ratio * spacing
        stats.update(
            by_nn=int(matched.sum()) - stats["by_id"],
            far_nn=int((dist > max_shift_ratio * spacing).sum()),
            spacing=spacing,
            max_nn_shift=float(dist.max()) if dist.size else 0.0,
        )
    return (w, matched, stats)


def _shell_floor(rad: np.ndarray, t_shell: float) -> np.ndarray:
    return 4.0 / 3.0 * np.pi * (np.asarray(rad, dtype=float) + float(t_shell)) ** 3


def repair_starved(
    pts: np.ndarray,
    rad: np.ndarray,
    obs,
    *,
    box: float,
    film: float,
    tess,
    dom: dict,
    seed: int,
    rounds: int = 3,
    margin: float = 1.05,
    n_try: int = 8,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    from scipy.spatial import cKDTree

    pts = np.asarray(pts, dtype=float).copy()
    rad = np.asarray(rad, dtype=float)
    solid = 4.0 / 3.0 * np.pi * rad**3
    stats = {"n_bad0": 0, "n_bad": 0, "rounds": 0, "n_moved": 0, "n_blocked": 0}
    for rnd in range(max(0, int(rounds))):
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base = np.asarray(tess.last_free_volume, dtype=float)
        if rnd == 0:
            stats["n_bad0"] = int((base < margin * solid).sum())
        bad = np.flatnonzero(base < margin * solid)
        stats["n_bad"] = int(len(bad))
        if not len(bad):
            break
        stats["rounds"] = rnd + 1
        tree = cKDTree(pts)
        r_max = float(rad.max())
        for i in bad:
            need = 2.0 * float(rad[i])
            for j in tree.query_ball_point(pts[i], need):
                if j == i or rad[j] > rad[i]:
                    continue
                d = pts[j] - pts[i]
                dist = float(np.linalg.norm(d))
                if dist >= need:
                    continue
                u = d / dist if dist > 1e-12 else np.array([1.0, 0.0, 0.0])
                moved = False
                for k in range(max(1, int(n_try))):
                    ang = 2.0 * np.pi * k / max(1, int(n_try))
                    a = np.array([np.cos(ang), np.sin(ang), 0.0])
                    p_dir = u + 0.35 * (a - u * float(a @ u))
                    nrm = np.linalg.norm(p_dir)
                    if nrm < 1e-09:
                        continue
                    cand = pts[i] + p_dir / nrm * need
                    if np.any(cand < rad[j]) or np.any(cand > box - rad[j]):
                        continue
                    near = tree.query_ball_point(cand, 2.0 * r_max + film)
                    ok = True
                    for m in near:
                        if m == j:
                            continue
                        if (
                            np.linalg.norm(cand - pts[m])
                            < rad[j] + rad[m] + film * 0.999
                            and np.linalg.norm(pts[j] - pts[m]) < rad[j] + rad[m] + film
                        ):
                            ok = False
                            break
                    if (
                        ok
                        and body_violations(cand[None, :], rad[j : j + 1], obs, film)[0]
                    ):
                        ok = False
                    if ok:
                        pts[j] = cand
                        moved = True
                        break
                if moved:
                    stats["n_moved"] += 1
                else:
                    stats["n_blocked"] += 1
        if verbose:
            log(
                f"  starvation repair {rnd + 1}: {len(bad)} starved, moved {stats['n_moved']} blockers, {stats['n_blocked']} could not move"
            )
    tess.evaluate(pts, np.zeros(len(pts)), dom)
    base = np.asarray(tess.last_free_volume, dtype=float)
    stats["n_bad"] = int((base < margin * solid).sum())
    if verbose:
        log(
            f"starvation repair: {stats['n_bad0']} -> {stats['n_bad']} particles below {margin:g}x their solid volume ({stats['rounds']} rounds, {stats['n_moved']} blockers moved)"
        )
    return (pts, stats)


def swap_starved(
    pts: np.ndarray,
    rad: np.ndarray,
    tgt: np.ndarray,
    *,
    tess,
    dom: dict,
    seed: int,
    rounds: int = 4,
    batch: int = 64,
    starved_frac: float = 0.05,
    slack_ratio: float = 3.0,
    verbose: bool = True,
) -> tuple[np.ndarray, dict]:
    from scipy.spatial import cKDTree

    pts = np.asarray(pts, dtype=float).copy()
    rad = np.asarray(rad, dtype=float)
    stats = {"n_bad0": 0, "n_bad": 0, "rounds": 0, "swaps": 0}
    for rnd in range(max(0, int(rounds))):
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base = np.asarray(tess.last_free_volume, dtype=float)
        n_bad = int((base < starved_frac * tgt).sum())
        if rnd == 0:
            stats["n_bad0"] = n_bad
        stats["n_bad"] = n_bad
        if n_bad == 0:
            break
        bad = np.flatnonzero(base < starved_frac * tgt)
        slack = np.flatnonzero(base > slack_ratio * tgt)
        if not len(slack):
            break
        tree = cKDTree(pts[slack])
        cand = pts.copy()
        pairs = []
        for i in bad[: max(1, int(batch))]:
            j = int(slack[int(tree.query(pts[i], k=1)[1])])
            cand[i], cand[j] = (pts[j], pts[i])
            pairs.append((int(i), j))
        tess.evaluate(cand, np.zeros(len(cand)), dom)
        base2 = np.asarray(tess.last_free_volume, dtype=float)
        n_new = int((base2 < starved_frac * tgt).sum())
        stats["rounds"] = rnd + 1
        if n_new < n_bad:
            pts = cand
            stats["swaps"] += len(pairs)
            stats["n_bad"] = n_new
            if verbose:
                log(
                    f"  starved swap {rnd + 1}: {n_bad} -> {n_new} squeezed cells ({len(pairs)} position swaps kept)"
                )
        else:
            if verbose:
                log(
                    f"  starved swap {rnd + 1}: {len(pairs)} swaps rejected ({n_bad} -> {n_new})"
                )
            break
    tess.evaluate(pts, np.zeros(len(pts)), dom)
    base = np.asarray(tess.last_free_volume, dtype=float)
    stats["n_bad"] = int((base < starved_frac * tgt).sum())
    if verbose:
        log(
            f"starved swap: {stats['n_bad0']} -> {stats['n_bad']} cells below {starved_frac:g}x their target ({stats['swaps']} swaps)"
        )
    return (pts, stats)


def resolve_volume_checkpoint(
    run_dir: Path, explicit: str | Path | None = None
) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"--volume-checkpoint not found: {path}")
        log(f"volume checkpoint: {path} (explicit)")
        return path
    path = run_dir / f"{run_dir.name}_volume_checkpoint.npz"
    if path.is_file():
        return path
    stem = run_dir.name.rsplit("_", 1)[0] if "_" in run_dir.name else run_dir.name
    cands = sorted(
        {p.parent for p in run_dir.parent.glob(f"{stem}_*/*_volume_checkpoint.npz")}
    )
    hint = (
        "\n  candidates (same arm, verify with the CSV guard below):\n"
        + "\n".join(
            (f"    --volume-checkpoint {c}/*_volume_checkpoint.npz" for c in cands)
        )
        if cands
        else "\n  no sibling directory of this arm carries one either"
    )
    raise FileNotFoundError(
        f"stage-2 volume checkpoint not found: {path}\n  a resumed stage-2 run does not write its own checkpoint, and this one resumed; pass --volume-checkpoint explicitly.{hint}"
    )


def _volume_checkpoint_path(cfg: SolveConfig, run: Path) -> Path:
    return resolve_volume_checkpoint(run, cfg.volume_checkpoint)


def _assert_checkpoint_matches_csv(ckpt, ids: pd.DataFrame, run: Path) -> None:
    is_real = np.asarray(ckpt["is_real"], dtype=bool)
    tgt_real = np.asarray(ckpt["target_volumes"], dtype=float)[is_real]
    n = len(ids)
    if n != len(tgt_real):
        raise ValueError(
            f"checkpoint/CSV mismatch for {run.name}: {n} CSV rows vs {len(tgt_real)} real particles in the checkpoint.  The chain aligns the i-th CSV row with the i-th real particle, so a filtered/subset CSV (some prod packs write one) or a checkpoint from another state cannot be used as-is"
        )
    if "target_volume" in ids.columns:
        d = np.abs(np.asarray(ids["target_volume"], dtype=float) - tgt_real)
        if d.max() > 1e-09 * max(float(np.abs(tgt_real).mean()), 1e-12):
            raise ValueError(
                f"checkpoint/CSV mismatch for {run.name}: stage-2 target volumes differ by up to {d.max():.3e} mm^3 -- the checkpoint belongs to a different stage-2 state"
            )
    if "target_diameter" in ids.columns and len(ckpt["diameters"]) == n:
        dd = np.abs(
            np.asarray(ids["target_diameter"], dtype=float)
            - np.asarray(ckpt["diameters"], dtype=float)
        )
        if dd.max() > 1e-09:
            raise ValueError(
                f"checkpoint/CSV mismatch for {run.name}: sieve diameters differ by up to {dd.max():.3e} mm -- particle order or state differs"
            )


def solve(cfg: SolveConfig) -> dict:
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(cfg.run)
    ids = pd.read_csv(run / "csv" / f"{run.name}_per_particle.csv")
    table = pd.read_csv(cfg.table)
    ckpt = np.load(_volume_checkpoint_path(cfg, run), allow_pickle=True)
    pts_all, tgt_all, is_real = (
        ckpt["points"],
        ckpt["target_volumes"],
        ckpt["is_real"],
    )
    _assert_checkpoint_matches_csv(ckpt, ids, run)
    t_start = time.time()
    _seed = seed_sites(cfg, ids, is_real, out, pts_all, table, tgt_all)
    (
        pts,
        rad,
        tgt,
        fine_ids,
        is_virt,
        diam,
        dom,
        obs,
        obs_tex,
        placed,
        n_drop,
        scale,
        w0_prev,
    ) = _seed
    tgt_table = np.asarray(tgt, dtype=float).copy()
    target_basis = "checkpoint" if cfg.resume_ckpt else "table"
    if cfg.resume_ckpt and str(cfg.target_room).startswith("physical"):
        target_basis = (
            "physical-room" if str(cfg.room_basis) == "material" else "physical-raise"
        )
        log(
            f"resume: target vector inherited from checkpoint (basis {target_basis}; the room branch is skipped for `not cfg.resume_ckpt`) ⇒ `result.npz::target_basis` is written per basis, so the delivery stage reuses instead of re-solving"
        )
    hot_active = False
    if cfg.resume_ckpt:
        w0 = w0_prev
        log("warm start from the resume checkpoint")
    elif cfg.hot_start:
        w_hot, matched, hstats = map_hot_weights(
            cfg.hot_start, pts, fine_ids, max_shift_ratio=cfg.hot_match_tol
        )
        if not matched.all() and cfg.hot_drop_far:
            far = ~matched
            n_far = int(far.sum())
            pts, rad, tgt = (pts[~far], rad[~far], tgt[~far])
            tgt_table = tgt_table[~far]
            fine_ids = fine_ids[~far]
            if is_virt.size:
                is_virt = is_virt[~far]
            w_hot = w_hot[~far]
            matched = matched[~far]
            n_drop += n_far
            tgt = tgt * (dom["volume"] / tgt.sum())
            hstats["dropped_far"] = n_far
            log(
                f"hot start: dropped {n_far} donor-less seeds, retargeted {len(pts)} seeds sum {tgt.sum():.4f}"
            )
        elif not matched.all():
            est = estimate_initial_weights(
                target_volumes=tgt, domain_spec=dom, mode=cfg.w0
            )
            far = ~matched
            knn = min(8, int(matched.sum()))
            if knn:
                from scipy.spatial import cKDTree

                _, idx = cKDTree(pts[matched]).query(pts[far], k=knn)
                idx = np.atleast_2d(idx)
                w_hot[far] = (
                    est[far]
                    - np.median(est[matched][idx], axis=1)
                    + np.median(w_hot[matched][idx], axis=1)
                )
            else:
                w_hot[far] = est[far]
            hstats["anchored_fill"] = int(far.sum())
        w0 = w_hot
        hot_active = True
        cfg.report_extra["hot_start"] = hstats
        log(
            f"hot start from {cfg.hot_start}: {int(matched.sum())}/{len(pts)} weights (by id {hstats['by_id']}, by nn {hstats['by_nn']}, far {hstats['far_nn']})"
        )
    elif cfg.w0_from:
        w0 = np.load(cfg.w0_from)["weights"]
        log(f"warm start from {cfg.w0_from}")
    elif cfg.w0 == "zero":
        w0 = np.zeros(len(pts))
    else:
        w0 = estimate_initial_weights(target_volumes=tgt, domain_spec=dom, mode=cfg.w0)
    tess = FreeDomainTessellation(
        obs,
        tess_threads=int(cfg.tess_threads),
        retry_fastfail=bool(getattr(cfg, "retry_fastfail", True)),
        fastfail_factor=float(getattr(cfg, "fastfail_factor", 10.0)),
    )
    log(f"tessellation extraction threads: {int(cfg.tess_threads)} (0 = serial)")
    log(
        f"ledger retry fast-fail: {('on' if tess.retry_fastfail else 'off')} (factor {tess.fastfail_factor:g}x ledger_tol={tess.ledger_tol:g})"
    )
    solid_v = 4.0 / 3.0 * np.pi * np.asarray(rad, dtype=float) ** 3
    floor = np.asarray(solid_v, dtype=float)
    if cfg.shell_floor:
        floor = _shell_floor(rad, float(cfg.shell_mm))
        if is_virt.size == len(rad) and is_virt.any():
            floor = np.where(is_virt, solid_v, floor)
    floor_solve = floor
    reb = {"n_capped": 0, "n_infeasible": 0, "piece": None}
    if cfg.starved_repair and (not cfg.resume_ckpt):
        pts, srep = repair_starved(
            pts,
            rad,
            obs,
            box=cfg.box,
            film=cfg.film,
            tess=tess,
            dom=dom,
            seed=cfg.seed,
            rounds=cfg.starved_rounds,
        )
        reb["starved_repair"] = srep
    tgt, target_basis, room_floor_req, floor_solve, base0, plan = plan_room_targets(
        cfg,
        dom,
        fine_ids,
        floor,
        pts,
        solid_v,
        table,
        tess,
        tgt_table,
        tgt,
        target_basis,
        floor_solve,
    )
    if cfg.starved_swap and (not cfg.resume_ckpt):
        pts, sswap = swap_starved(
            pts,
            rad,
            tgt,
            tess=tess,
            dom=dom,
            seed=cfg.seed,
            rounds=cfg.starved_swap_rounds,
            batch=cfg.starved_swap_batch,
        )
        reb["starved_swap"] = sswap
    if cfg.w0_starved_scale > 0.0:
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base_probe = np.asarray(tess.last_free_volume, dtype=float)
        starved0 = base_probe < float(cfg.prune_ratio) * np.maximum(tgt, floor)
        if starved0.any():
            r_eq = (3.0 * tgt[starved0] / (4.0 * np.pi)) ** (1.0 / 3.0)
            w0[starved0] = float(cfg.w0_starved_scale) * r_eq**2
            log(
                f"w0 seed: {int(starved0.sum())} starved cells start at w = {cfg.w0_starved_scale:g} r_eq^2 (median {np.median(w0[starved0]):.4g})"
            )
    if cfg.prune_ratio > 0.0 and (not cfg.resume_ckpt):
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base0 = tess.last_free_volume
        if cfg.prune_mode == "rebalance" and room_floor_req is not None:
            log(
                f"target rebalance (pre-solve): SKIPPED — physical room targets carry their own degeneracy guard ({cfg.room_prune_mode} criterion, ρ={cfg.room_prune_ratio:g})"
            )
        elif cfg.prune_mode == "rebalance":
            tgt, rb = _rebalance_targets(
                tgt,
                base0,
                floor=floor,
                domain_volume=float(dom["volume"]),
                is_virt=is_virt,
                prune_ratio=float(cfg.prune_ratio),
                cap_ratio=float(cfg.shell_cap_ratio),
            )
            reb["n_capped"] = reb.get("n_capped", 0) + rb["n_capped"]
            reb["n_infeasible"] = max(reb.get("n_infeasible", 0), rb["n_infeasible"])
            log(
                f"target rebalance: {rb['n_capped']} starved targets clamped (shell floor {100 * rb['floor_fraction']:.1f}% of |Omega'|), none dropped; {rb['n_infeasible']} particles cannot hold solid+shell"
            )
        else:
            keep = base0 > float(cfg.prune_ratio) * tgt
            n_here = int((~keep).sum())
            n_drop += n_here
            if n_here:
                log(
                    f"pruned {n_here} starved seeds (base/target < {cfg.prune_ratio:g}, base min {base0.min():.3g})"
                )
                pts, rad, tgt, w0 = (pts[keep], rad[keep], tgt[keep], w0[keep])
                floor = floor[keep]
                tgt_table = tgt_table[keep]
                fine_ids = fine_ids[keep]
                if is_virt.size:
                    is_virt = is_virt[keep]
                tgt = tgt * (dom["volume"] / tgt.sum())
                log(f"retargeted: {len(pts)} seeds, sum {tgt.sum():.4f}")
    if cfg.target_override_npz:
        from laguerre_core.chain._target_override import apply_target_override

        tgt, _ovr = apply_target_override(
            tgt,
            cfg.target_override_npz,
            floor=floor,
            domain_volume=float(dom["volume"]),
            log=log,
        )
        cfg.report_extra["target_override"] = _ovr
    if cfg.auto_params:
        from laguerre_core.alexandrov._jacobian import _build_weight_jacobian
        from laguerre_core.free_domain._solver_params import (
            recommend_solver_params,
            sigma2_from_jacobian,
        )

        t_ap = time.time()
        cells_ap, _clip_ap = tess.evaluate(pts, w0, dom)
        base_ap = tess.last_free_volume
        jac_ap = _build_weight_jacobian(
            cells=cells_ap, points=pts, count=len(pts), min_internal_face_area=1e-09
        )
        s2 = sigma2_from_jacobian(jac_ap)
        diam = 2.0 * np.asarray(rad, dtype=float)
        vol_ap = np.asarray([c.volume for c in cells_ap], dtype=float)
        rec = recommend_solver_params(
            targets=tgt,
            base_volumes=base_ap,
            span=float(diam.max() / diam.min())
            if diam.size and diam.min() > 0
            else 1.0,
            sigma2=s2,
            rho=float(cfg.auto_params_rho),
            domain_edge=float(cfg.box),
            max_cell_eq_diameter=float(((6.0 * vol_ap / np.pi) ** (1.0 / 3.0)).max())
            if vol_ap.size
            else None,
        )
        if not cfg.stages_explicit:
            cfg.stages = int(rec["stages"])
        cfg.stage_power = float(rec["stage_power"])
        if not bool(getattr(cfg, "max_stage_iter_explicit", False)):
            cfg.max_stage_iter = int(rec["max_stage_iter"])
        cfg.damping_initial = float(rec["damping_initial"])
        cfg.damping_min = float(rec["damping_min"])
        cfg.damping_max = float(rec["damping_max"])
        cfg.damping_growth = float(rec["damping_growth"])
        cfg.auto_prune = float(rec["auto_prune"])
        cfg.report_extra["auto_params"] = rec
        log(
            f"auto-params ({time.time() - t_ap:.0f}s): L={rec['L_typ_radius_mm']:.4f} mm rms_base={rec['rms_base_at_w0']:.3f} span={rec['span']:.1f} sigma2={s2:.3e} -> initial={cfg.damping_initial:.4f} min={cfg.damping_min:.3e} max={cfg.damping_max:.2f} stages={cfg.stages} (prune ratios stay {cfg.prune_ratio:g}/{cfg.auto_prune:g})"
        )
    if hot_active:
        cfg.stages = int(cfg.hot_stages)
        cfg.stage_power = 1.0
        cfg.max_stage_iter = max(int(cfg.max_stage_iter), int(cfg.hot_max_iter))
        if cfg.hot_damping_min is not None:
            cfg.damping_min = float(cfg.hot_damping_min)
        if cfg.hot_damping_floor_rel is not None:
            cfg.damping_floor_rel = float(cfg.hot_damping_floor_rel)
        cfg.report_extra.setdefault("hot_start", {})
        cfg.report_extra["hot_start"].update(
            stages=cfg.stages,
            max_stage_iter=cfg.max_stage_iter,
            damping_min=cfg.damping_min,
            damping_floor_rel=cfg.damping_floor_rel,
        )
        log(
            f"hot-start policy: stages={cfg.stages} max_stage_iter={cfg.max_stage_iter} damping_min={cfg.damping_min:g} damping_floor_rel={cfg.damping_floor_rel:g}"
        )
    _loop = run_solve_rounds(
        cfg,
        dom,
        pts,
        rad,
        tgt,
        fine_ids,
        is_virt,
        floor,
        tgt_table,
        n_drop,
        obs,
        tess,
        out,
        reb,
        room_floor_req,
        floor_solve,
        hot_active,
        w0,
    )
    report = write_solve_artifacts(
        cfg,
        _seed,
        _loop,
        out=out,
        run=run,
        tess=tess,
        plan=plan,
        base0=base0,
        room_floor_req=room_floor_req,
        floor_solve=floor_solve,
        target_basis=target_basis,
        reb=reb,
        t_start=t_start,
    )
    return report
