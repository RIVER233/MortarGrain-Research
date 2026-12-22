from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import sys
import time
from pathlib import Path
import numpy as np

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.chain._script_log import log
from laguerre_core.chain._solve_caliber import (
    _film_hard_floor,
    _room_coating_from_film,
    particle_ids_from_rows,
    table_rows_from_slots,
)


def _fine_rows_and_pids(
    table, fine_ids, fine_mask, solid_v
) -> tuple[np.ndarray, np.ndarray]:
    fine_mask = np.asarray(fine_mask, dtype=bool)
    slots = np.asarray(fine_ids, dtype=np.int64)[fine_mask]
    rows = table_rows_from_slots(table, slots, label="fine_ids")
    want = np.asarray(solid_v, dtype=float)[fine_mask]
    have = np.asarray(table["target_volume"], dtype=float)[rows]
    if have.shape != want.shape or not np.allclose(have, want, rtol=1e-09, atol=1e-12):
        raise SystemExit(
            "the fine end's fine_ids do not match the sampling-table row order (bare-volume fingerprint mismatch) -- refusing to pair by position"
        )
    return (rows, particle_ids_from_rows(table, rows))


def plan_room_targets(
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
) -> tuple[
    np.ndarray, str, np.ndarray | None, np.ndarray, np.ndarray | None, dict | None
]:
    room_probe: dict = {}
    room_floor_req: np.ndarray | None = None
    base0 = None
    plan: dict | None = None
    if (
        str(cfg.target_room) == "physical"
        and str(cfg.room_basis) == "material"
        and (not cfg.resume_ckpt)
    ):
        from laguerre_core.free_domain._texture_room import (
            ETA_HAT_SOURCE,
            room_target_vector,
        )

        t_room = time.time()
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base0 = np.asarray(tess.last_free_volume, dtype=float)
        _fc0 = tess.last_free_cells
        if _fc0 is None:
            from laguerre_core.free_domain._clip import free_cells

            _fc0 = free_cells(pts, np.zeros(len(pts)), dom)
        _cid0 = np.asarray(_fc0.cell_ids, np.int64)
        if len(_cid0) != len(pts):
            raise SystemExit(
                f"the physical room target requires the unweighted graph to give a cell for **every** site (no site of the fine RSA should miss its power cell), but this evaluation is short {len(pts) - len(_cid0)} -- refusing to continue (losing a cell = losing a particle)."
            )
        thin0 = np.zeros(len(pts))
        thin0[_cid0] = np.asarray(_fc0.thin_ratio(), float)
        fine_mask = np.asarray(fine_ids, dtype=np.int64) >= 0
        solid_all = solid_v.copy()
        _rows_f, _pids_f = _fine_rows_and_pids(table, fine_ids, fine_mask, solid_v)
        _sh = table.iloc[_rows_f]
        _coat, _t_min = _room_coating_from_film(
            table, _pids_f, np.ones(len(_pids_f), bool), cfg
        )
        plan = room_target_vector(
            solid=solid_all,
            fine=fine_mask,
            floor_other=np.asarray(floor, float),
            domain_volume=float(dom["volume"]),
            texture_target=str(cfg.room_texture_target),
            mtd=_sh["Surface_MTD"].to_numpy(float),
            psi=_sh["Geometry_Sphericity"].to_numpy(float),
            subdiv=int(cfg.room_subdiv),
            l_min=2,
            l_max=int(cfg.room_l_max),
            alpha=float(cfg.room_alpha),
            q=float(cfg.room_q),
            thin_ratio=thin0 if bool(cfg.room_eta_hat) else None,
            coating=_coat,
            paste_slack=str(cfg.room_paste_floor) == "slack",
            coating_floor_mm=_film_hard_floor(cfg, _t_min),
            base=base0,
            centroid=pts,
            prune_ratio=float(cfg.room_prune_ratio),
            cap_ratio=float(cfg.room_cap_ratio),
            prune_mode=str(cfg.room_prune_mode),
        )
        tgt = np.asarray(plan["target"], float)
        target_basis = "physical-room"
        rf = plan["rf"]
        _req = np.asarray(plan["floor_req"], float)
        room_floor_req = _req
        floor_solve = np.asarray(plan["floor"], float)
        room_probe = {
            "basis": "physical (texture room + star factor + area-weighted film)",
            "texture_target": str(cfg.room_texture_target),
            "coating": plan.get("coating"),
            "paste_slack": plan.get("paste_slack"),
            "film_lambda": plan.get("film_lambda"),
            "film_floor_um": plan.get("film_floor_um"),
            "film_t_p50_um": plan.get("film_t_p50_um"),
            "spectrum": dict(plan["spectrum"]),
            "eta_hat_on": bool(cfg.room_eta_hat),
            "eta_hat_source": str(ETA_HAT_SOURCE) if bool(cfg.room_eta_hat) else None,
            "eta_hat_p10_p50_p90": [
                float(v)
                for v in np.percentile(plan["eta_hat"][fine_mask], [10, 50, 90])
            ]
            if bool(cfg.room_eta_hat)
            else None,
            "prune_mode": str(cfg.room_prune_mode),
            "prune_ratio": float(cfg.room_prune_ratio),
            "cap_ratio": float(cfg.room_cap_ratio),
            "n_capped": int(plan["n_capped"]),
            "n_capped_capacity": int(plan["n_capped_capacity"]),
            "beta_p50": float(np.median(rf["beta"])),
            "amplitude_p50": float(np.median(rf["amplitude"])),
            "psi_predicted_p50": float(np.median(rf["psi_predicted"])),
            "floor_sum_mm3": float(plan["floor_sum_mm3"]),
            "floor_req_sum_mm3": float(plan["floor_req_sum_mm3"]),
            "req_above_floor_sum_mm3": float(plan["req_above_floor_sum_mm3"]),
            "extra_film_sum_mm3": float(plan["extra_film_sum_mm3"]),
            "extra_film_um": float(plan["extra_film_um"]),
            "domain_volume_mm3": float(plan["domain_volume"]),
            "target_sum_mm3": float(plan["target_sum_mm3"]),
            "n_target_at_floor_req": int((tgt <= _req * (1.0 + 1e-09)).sum()),
            "seconds": float(time.time() - t_room),
        }
        cfg.report_extra["room_target"] = room_probe
        log(
            f"physical room targets (prerequisite of the **single global solve**, {room_probe['seconds']:.0f}s): β* p50 {room_probe['beta_p50']:.4f}, η̂ p50 {(room_probe['eta_hat_p10_p50_p90'] or [1.0, 1.0, 1.0])[1]:.4f}; Σfloor {plan['floor_sum_mm3']:.1f} → Σfloor/η̂ {plan['floor_req_sum_mm3']:.1f} (+{plan['req_above_floor_sum_mm3']:.1f}) ⇒ film {1000 * plan['extra_film_um']:.2f} µm ({1000 * plan['extra_film_um_no_eta']:.2f} without η̂); coating waterfall λ {float(plan.get('film_lambda', 1.0)):.4f}"
            + (
                ""
                if plan.get("film_t_p50_um") is None
                else f" (film p50 {plan['film_t_p50_um']:.1f} µm, hard floor {plan['film_floor_um']:.1f} µm)"
            )
            + f"; fragment caps {plan['n_capped']} particles ({cfg.room_prune_mode} criterion), capacity caps {plan['n_capped_capacity']} particles; particles pinned at floor/η̂ {room_probe['n_target_at_floor_req']}; Σtgt {plan['target_sum_mm3']:.6f} vs |Ω′| {plan['domain_volume']:.6f}"
        )
    if (
        cfg.target_from_diagram
        and (not cfg.resume_ckpt)
        and (
            not (
                str(cfg.target_room) == "physical" and str(cfg.room_basis) == "material"
            )
        )
    ):
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base0 = np.asarray(tess.last_free_volume, dtype=float)
        clipped = base0 < floor
        tgt = np.where(clipped, floor, base0)
        rest = ~clipped
        if rest.any() and tgt[rest].sum() > 0.0:
            scale_t = (float(dom["volume"]) - float(tgt[clipped].sum())) / float(
                tgt[rest].sum()
            )
            tgt[rest] *= scale_t
        extra = tgt - floor
        if extra.sum() > 0.0:
            extra *= (float(dom["volume"]) - float(floor.sum())) / float(extra.sum())
        tgt = floor + extra
        target_basis = "diagram"
        log(
            f"targets from the diagram: {int(clipped.sum())} cells sit at their floor (they need weight), the rest start at their own unweighted volume (scale {(scale_t if rest.any() else float('nan')):.6f})"
        )
        _dd = np.abs(tgt - tgt_table) / np.maximum(tgt_table, 1e-30)
        log(
            f"  BASIS SWITCH table -> diagram: sum {tgt_table.sum():.4f} -> {tgt.sum():.4f} (both rescaled onto |Omega'|), per-cell |d| median {np.median(_dd) * 100:.1f}% p95 {np.percentile(_dd, 95) * 100:.1f}%; the TABLE basis is kept in result.npz['target_table'] and in the per-particle CSV"
        )
    if (
        str(cfg.target_room) == "physical"
        and str(cfg.room_basis) == "raise"
        and (not cfg.resume_ckpt)
    ):
        from laguerre_core.free_domain._clip import free_cells as _free_cells
        from laguerre_core.free_domain._texture_room import (
            ETA_HAT_SOURCE,
            raise_to_requirement,
            room_target_vector,
        )

        t_room = time.time()
        tess.evaluate(pts, np.zeros(len(pts)), dom)
        base0 = np.asarray(tess.last_free_volume, dtype=float)
        _fc0r = tess.last_free_cells
        if _fc0r is None:
            _fc0r = _free_cells(pts, np.zeros(len(pts)), dom)
        _cid0r = np.asarray(_fc0r.cell_ids, np.int64)
        if len(_cid0r) != len(pts):
            raise SystemExit(
                f"the physical room target requires the unweighted graph to give a cell for every site, but this evaluation is short {len(pts) - len(_cid0r)} -- refusing to continue (losing a cell = losing a particle)."
            )
        thin0r = np.zeros(len(pts))
        thin0r[_cid0r] = np.asarray(_fc0r.thin_ratio(), float)
        fine_mask_r = np.asarray(fine_ids, dtype=np.int64) >= 0
        _rows_fr, _pids_fr = _fine_rows_and_pids(table, fine_ids, fine_mask_r, solid_v)
        _shr = table.iloc[_rows_fr]
        _coat_r, _t_min_r = _room_coating_from_film(
            table, _pids_fr, np.ones(len(_pids_fr), bool), cfg
        )
        plan_r = room_target_vector(
            solid=solid_v.copy(),
            fine=fine_mask_r,
            floor_other=np.asarray(floor, float),
            domain_volume=float(dom["volume"]),
            texture_target=str(cfg.room_texture_target),
            mtd=_shr["Surface_MTD"].to_numpy(float),
            psi=_shr["Geometry_Sphericity"].to_numpy(float),
            subdiv=int(cfg.room_subdiv),
            l_min=2,
            l_max=int(cfg.room_l_max),
            alpha=float(cfg.room_alpha),
            q=float(cfg.room_q),
            thin_ratio=thin0r if bool(cfg.room_eta_hat) else None,
            coating=_coat_r,
            paste_slack=str(cfg.room_paste_floor) == "slack",
            coating_floor_mm=_film_hard_floor(cfg, _t_min_r),
            base=base0,
            centroid=pts,
            prune_ratio=float(cfg.room_prune_ratio),
            cap_ratio=float(cfg.room_cap_ratio),
            prune_mode=str(cfg.room_prune_mode),
        )
        _reqr = np.asarray(plan_r["floor_req"], float)
        if str(target_basis) != "diagram":
            raise SystemExit(
                f"`--target-room-basis raise` needs diagram-basis targets as its floor (`--target-from-diagram`), but target_basis={target_basis!r} -- refusing to continue."
            )
        tgt, _raise_info = raise_to_requirement(tgt, _reqr, float(dom["volume"]))
        target_basis = "physical-raise"
        room_floor_req = _reqr
        floor_solve = np.asarray(plan_r["floor"], float)
        plan = plan_r
        rf_r = plan_r["rf"]
        _eta_pct = (
            [
                float(v)
                for v in np.percentile(plan_r["eta_hat"][fine_mask_r], [10, 50, 90])
            ]
            if bool(cfg.room_eta_hat)
            else None
        )
        room_probe = {
            "basis": "physical (diagram raised to floor/η̂, shaved back on slack only)",
            "raise": dict(_raise_info),
            "texture_target": str(cfg.room_texture_target),
            "spectrum": dict(plan_r["spectrum"]),
            "eta_hat_on": bool(cfg.room_eta_hat),
            "eta_hat_source": str(ETA_HAT_SOURCE) if bool(cfg.room_eta_hat) else None,
            "eta_hat_p10_p50_p90": _eta_pct,
            "prune_mode": str(cfg.room_prune_mode),
            "prune_ratio": float(cfg.room_prune_ratio),
            "cap_ratio": float(cfg.room_cap_ratio),
            "n_capped": int(plan_r["n_capped"]),
            "n_capped_capacity": int(plan_r["n_capped_capacity"]),
            "beta_p50": float(np.median(rf_r["beta"])),
            "amplitude_p50": float(np.median(rf_r["amplitude"])),
            "psi_predicted_p50": float(np.median(rf_r["psi_predicted"])),
            "floor_sum_mm3": float(plan_r["floor_sum_mm3"]),
            "floor_req_sum_mm3": float(plan_r["floor_req_sum_mm3"]),
            "req_above_floor_sum_mm3": float(plan_r["req_above_floor_sum_mm3"]),
            "extra_film_sum_mm3": float(plan_r["extra_film_sum_mm3"]),
            "extra_film_um": float(plan_r["extra_film_um"]),
            "domain_volume_mm3": float(plan_r["domain_volume"]),
            "target_sum_mm3": float(np.asarray(tgt, float).sum()),
            "n_target_at_floor_req": int(
                (np.asarray(tgt, float) <= _reqr * (1.0 + 1e-09)).sum()
            ),
            "seconds": float(time.time() - t_room),
        }
        cfg.report_extra["room_target"] = room_probe
        log(
            f"physical room targets (basis=raise, prerequisite of the **single global solve**, {room_probe['seconds']:.0f}s): diagram targets as the base, raised {_raise_info['n_raised']} particles ({_raise_info['raised_mm3']:.2f} mm³) to floor/η̂, shaved back by (tgt−req) {_raise_info['shaved_mm3']:.2f} mm³ ({100 * _raise_info['shave_fraction_of_surplus']:.1f} % of the surplus); {_raise_info['n_changed']} particles touched, max raise {_raise_info['max_raise_factor']:.1f}×; film {1000 * plan_r['extra_film_um']:.2f} µm; η̂ p50 {(_eta_pct or [1.0, 1.0, 1.0])[1]:.4f}; Σtgt {_raise_info['target_sum_mm3']:.6f} vs |Ω′| {_raise_info['domain_volume']:.6f}"
        )
    return (tgt, target_basis, room_floor_req, floor_solve, base0, plan)
