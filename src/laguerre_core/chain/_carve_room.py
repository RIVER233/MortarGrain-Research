from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import sys
import time
from pathlib import Path
import numpy as np

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.free_domain._solve_artifact import floor_bare_from_npz as _floor_bare
from laguerre_core.free_domain._solve_artifact import (
    floor_solve_from_npz as _floor_solve,
)

REUSE_ROOM_BASIS = ("physical-room", "physical-raise")


def _slack_only_transfer(
    tgt: np.ndarray,
    floor: np.ndarray,
    v: np.ndarray,
    cell_ids: np.ndarray,
    cell_ptr: np.ndarray,
    face_adjacent: np.ndarray,
    *,
    serve: np.ndarray | None = None,
    lower: np.ndarray | None = None,
    tol: float = 1e-06,
) -> dict:
    tgt = np.asarray(tgt, float)
    lo = np.asarray(floor, float) if lower is None else np.asarray(lower, float)
    if lo.shape != np.asarray(floor, float).shape:
        raise ValueError(
            f"lower shape {lo.shape} != floor shape {np.asarray(floor).shape}"
        )
    if np.any(lo < np.asarray(floor, float) * (1.0 - 1e-12)):
        raise ValueError(
            "lower is the cell volume each particle needs, so it cannot be below floor (floor/η̂ ≥ floor)"
        )
    owner = np.repeat(
        np.asarray(cell_ids, np.int64), np.diff(np.asarray(cell_ptr, np.int64))
    )
    short = np.asarray(v, float) < lo * (1.0 - tol)
    if serve is not None:
        short = short & np.asarray(serve, bool)
    short = np.flatnonzero(short)
    nbr: dict[int, list[int]] = {}
    for e, j in enumerate(np.asarray(face_adjacent, np.int64)):
        if j >= 0:
            nbr.setdefault(int(owner[e]), []).append(int(j))
    moved = 0.0
    pairs = 0
    n_unserved = 0
    for i in short:
        need = float(lo[i] - v[i])
        nb = np.asarray(nbr.get(int(i), []), np.int64)
        if not len(nb) or need <= 0.0:
            n_unserved += 1
            continue
        avail = np.maximum(tgt[nb] - lo[nb], 0.0)
        s = float(avail.sum())
        if s <= 0.0:
            n_unserved += 1
            continue
        take = min(need, s)
        tgt[nb] -= avail / s * take
        tgt[i] += take
        moved += take
        pairs += int((avail > 0).sum())
    return {
        "n_short": int(len(short)),
        "n_pairs": int(pairs),
        "moved_mm3": float(moved),
        "n_unserved": int(n_unserved),
        "lower_is_floor_req": lower is not None,
    }


def _prefer_recorded_plan(
    plan: dict,
    z,
    *,
    weights_from: bool,
    omega_spec: float,
    fine_mask: np.ndarray,
    area_all: np.ndarray,
    log,
) -> tuple:
    keys = z.files if hasattr(z, "files") else z.keys()
    if not weights_from or not all(
        (k in keys for k in ("target", "target_floor", "target_floor_req"))
    ):
        return (plan["floor"], plan["floor_req"], plan["eta_hat"])
    t_art = np.asarray(z["target"], float)
    if t_art.shape != np.asarray(plan["target"]).shape:
        log(
            f"  ⚠ [reuse] artifact `target` shape {t_art.shape} != computed {np.asarray(plan['target']).shape} ⇒ **not overriding**, keeping the computed one"
        )
        return (plan["floor"], plan["floor_req"], plan["eta_hat"])
    t_carve = np.asarray(plan["target"], float)
    rel = float(np.max(np.abs(t_carve - t_art) / np.maximum(np.abs(t_art), 1e-12)))
    plan["target_carve_side"] = t_carve.copy()
    plan["target"] = t_art
    plan["floor"] = _floor_solve(z)
    plan["floor_req"] = np.asarray(z["target_floor_req"], float)
    if "target_eta_hat" in keys:
        _eta_rec = np.asarray(z["target_eta_hat"], float)
        if _eta_rec.ndim != 1 or not np.all(np.isfinite(_eta_rec)):
            log(
                "  [reuse] artifact target_eta_hat is a degenerate record ⇒ eta branch bookkeeping off"
            )
        else:
            plan["eta_hat"] = _eta_rec
    floor, req, eta = (plan["floor"], plan["floor_req"], plan["eta_hat"])
    plan["target_sum_mm3"] = float(plan["target"].sum())
    plan["floor_sum_mm3"] = float(floor.sum())
    plan["floor_req_sum_mm3"] = float(req.sum())
    plan["req_above_floor_sum_mm3"] = float((req - floor).sum())
    plan["extra_film_sum_mm3"] = float((plan["target"] - req)[fine_mask].sum())
    plan["extra_film_um"] = (
        1000.0
        * plan["extra_film_sum_mm3"]
        / max(float(area_all[fine_mask].sum()), 1e-12)
    )
    log(
        f"  [reuse] target vector taken from the **artifact** (`result.npz::target`): Σtgt {plan['target'].sum():.6f} vs |Ω′| {omega_spec:.6f}; carve-side computed one differs by max|Δ|/tgt = {rel:.4e} (large when the two floors use different conventions; that is **expected**)"
    )
    return (floor, req, eta)


def _physical_room_solve(
    z,
    pts_all: np.ndarray,
    w_all: np.ndarray,
    fine_sel: np.ndarray,
    slots: np.ndarray,
    solid_fine: np.ndarray,
    shape,
    *,
    omega: float,
    texture_target: str,
    fine_subdiv: int,
    l_max: int,
    alpha: float,
    q: float,
    iters: int,
    tess_threads: int,
    log,
    tol: float = 0.005,
    room_cap_ratio: float = 3.0,
    room_starve_tol: float = 0.01,
    room_prune_ratio: float = 0.02,
    room_prune_mode: str = "local",
    room_eta_hat: bool = False,
    weights_from: str | None = None,
    phase1_iters: int | None = None,
    max_trials: int = 3,
    jacobi_fallback: bool = True,
    line_search_rel: bool = True,
    paste_passes: int = 3,
    paste_iters: int = 4,
    eta_hat: bool = True,
    save_to: str | None = None,
) -> tuple[np.ndarray, dict, dict]:
    from laguerre_core.free_domain._alexandrov_bridge import free_domain_spec
    from laguerre_core.free_domain._texture_room import (
        ETA_HAT_SOURCE,
        room_target_vector,
    )
    from laguerre_core.free_domain._volume_solve import solve_free_domain_weights
    from laguerre_core.chain._obstacle_check import obstacles_from_result

    t0 = time.time()
    _bare_ref = np.asarray(_floor_bare(z), float)[np.asarray(fine_sel, np.int64)]
    _sf = np.asarray(solid_fine, float)
    if _sf.shape != _bare_ref.shape:
        raise SystemExit(
            f"`solid_fine` shape {_sf.shape} != artifact bare floor {_bare_ref.shape} — refusing to continue"
        )
    if float(np.abs(_sf - _bare_ref).max()) > 1e-09 * max(
        float(np.abs(_bare_ref).max()), 1.0
    ):
        raise SystemExit(
            f"`solid_fine` uses the wrong convention: it does not match `result.npz::target_floor_bare[fine_sel]` (fine-end **bare aggregate** volume) (Σ {_sf.sum():.3f} vs {_bare_ref.sum():.3f}, max|Δ| {float(np.abs(_sf - _bare_ref).max()):.6g}). What was passed is probably `target`/`target_floor` (cell target / solver floor). Both `floor_i = solid_i(1+β*_i)` and `A_i = π d_i²/ψ_i` need the **bare solid**; a wrong input makes carve compute a different target vector (ΣA off by 1.68× measured) and blow up downstream with 'room does not fit'. Pass the fine-end bare aggregate volume instead."
        )
    obs = obstacles_from_result(z)
    box = float(np.asarray(z["points"], float).max()) + 1e-09
    dom = free_domain_spec({"type": "box", "limits": np.array([[0.0, box]] * 3)}, obs)
    omega_spec = float(dom["volume"])
    drift = abs(omega_spec - float(omega)) / max(omega_spec, 1.0)
    if drift > 0.001:
        raise SystemExit(
            f"Ω′ convention mismatch: geometric reconstruction gives {omega_spec:.6f} mm³, run free_volume total {float(omega):.6f} mm³ (difference {100 * drift:.4f}%) — room targets would land on the wrong domain; only float-level differences are acceptable, refusing to continue."
        )
    if drift > 1e-09:
        log(
            f"  ⚠ Ω′ reconstruction differs by {100 * drift:.2e}% ({omega_spec:.6f} vs {float(omega):.6f}): closing on the **reconstructed** domain, target sum = that domain volume"
        )
    from laguerre_core.free_domain._clip import clip_cells, free_cells

    _fc = free_cells(pts_all, np.zeros(len(pts_all)), dom)
    _cl = clip_cells(_fc, obs, n_threads=int(tess_threads))
    base_all = np.zeros(len(pts_all))
    base_all[_fc.cell_ids] = _cl.free_volume
    thin0 = np.asarray(_fc.thin_ratio(), float)
    _thin_for_plan = thin0 if eta_hat else None
    solid_all = np.zeros(len(pts_all))
    solid_all[fine_sel] = solid_fine
    fine_mask = np.zeros(len(pts_all), bool)
    fine_mask[fine_sel] = True
    _psi_arr = np.asarray(shape["Geometry_Sphericity"], float)
    if len(_psi_arr) == len(pts_all):
        _sub_psi = _psi_arr[fine_mask]
    elif len(_psi_arr) == int(fine_mask.sum()):
        _sub_psi = _psi_arr
    else:
        _sub_psi = np.full(int(fine_mask.sum()), np.nan)
    _fo = np.asarray(_floor_bare(z), float)
    from laguerre_core.free_domain._texture_room import room_floor as _rf_fn

    _r_eq_all = (3.0 * solid_all / (4.0 * np.pi)) ** (1.0 / 3.0)
    _tex = _rf_fn(
        solid_all[fine_mask],
        target=str(texture_target),
        mtd=np.asarray(shape["Surface_MTD"], float)[fine_mask]
        if len(shape) == len(pts_all)
        else np.asarray(shape["Surface_MTD"], float),
        r_eq=_r_eq_all[fine_mask],
        psi=_sub_psi,
    )
    log(
        f"[plan-input] n_pts {len(pts_all)} n_fine {int(fine_mask.sum())} | Σsolid_fine {float(np.sum(solid_fine)):.3f} Σsolid_all {float(solid_all.sum()):.3f} | Σfloor_other {float(_fo.sum()):.3f} (~fine part {float(_fo[~fine_mask].sum()):.3f}) | Σtex_floor_fine {float(np.sum(_tex['floor'])):.3f} (β* p50 {float(np.median(_tex['beta'])):.4f}) | shape rows {len(_psi_arr)} ψ p50 {float(np.median(_psi_arr)):.4f} | ψ subset length {len(_sub_psi)} | ΣA(π d²/ψ) {float((np.pi * (2 * (3 * solid_all[fine_mask] / (4 * np.pi)) ** (1 / 3)) ** 2 / np.maximum(_sub_psi, 1e-06)).sum()):.3f}"
    )
    plan = room_target_vector(
        solid=solid_all,
        fine=fine_mask,
        floor_other=_floor_bare(z),
        domain_volume=omega_spec,
        texture_target=str(texture_target),
        mtd=shape["Surface_MTD"].to_numpy(float),
        psi=shape["Geometry_Sphericity"].to_numpy(float),
        subdiv=int(fine_subdiv),
        l_min=2,
        l_max=int(l_max),
        alpha=float(alpha),
        q=float(q),
        thin_ratio=_thin_for_plan,
        base=base_all,
        centroid=np.asarray(pts_all, float),
        prune_ratio=float(room_prune_ratio),
        cap_ratio=float(room_cap_ratio),
        prune_mode=str(room_prune_mode),
        closure_allow_overflow=bool(weights_from),
    )
    if plan.get("closure_overflow"):
        _ov = plan["closure_overflow"]
        log(
            f"  ⚠ carve-side computed vector exceeds |Ω′| by {_ov['excess_mm3']:.2f} mm³ (Σfloor/η̂ {_ov['req_sum_mm3']:.1f} vs domain {_ov['domain_mm3']:.1f}; the two floor conventions differ, final override uses the artifact target, not a hard failure here)"
        )
    rf = plan["rf"]
    floor_all = plan["floor"]
    area_all = plan["area"]
    req_all = plan["floor_req"]
    eta_all = plan["eta_hat"]
    floor_all, req_all, eta_all = _prefer_recorded_plan(
        plan,
        z,
        weights_from=bool(weights_from),
        omega_spec=omega_spec,
        fine_mask=fine_mask,
        area_all=area_all,
        log=log,
    )
    log(
        f"Physical room target (texture source {texture_target}): β* p50 {np.median(rf['beta']):.4f}, a p50 {np.median(rf['amplitude']):.4f} (predicted ψ p50 {np.median(rf['psi_predicted']):.4f}, MTD/r p50 {np.median(rf['mtd_over_r_predicted']):.4f})"
        + f"; fragment clipping ({room_prune_mode} criterion) {plan['n_capped']}"
        + f"; capacity clip {plan['n_capped_capacity']} (base×{room_cap_ratio:g})"
    )
    r_eq_fine = (3.0 * solid_fine / (4.0 * np.pi)) ** (1.0 / 3.0)
    _cell_fine = float(plan["target"][fine_sel].sum())
    _agg_fine = float(solid_fine.sum())
    _reserve = float(floor_all[fine_mask].sum() - solid_fine.sum())
    _a_sum = float(plan["area"][fine_sel].sum())
    _paste = _cell_fine - _agg_fine
    log(
        f"  budget convention (room = cell): cells {_cell_fine:.2f} = aggregate {_agg_fine:.2f} + paste {_paste:.2f} mm³ ({100 * _paste / _cell_fine:.1f}%); within floor (texture reserve) {_reserve:.2f} = {100 * _reserve / _paste:.1f}% of paste, floor/η̂ raises the requirement by {plan['req_above_floor_sum_mm3']:.2f}; outside floor {plan['extra_film_sum_mm3']:.2f} = {100 * plan['extra_film_sum_mm3'] / _paste:.1f}% | ΣA {_a_sum:.1f} mm² ⇒ **mean film thickness budget {1000 * _paste / _a_sum:.2f} μm** (estimate only; the actual film is non-uniform after carving)"
    )
    _mtd_tab = float(np.median(shape["Surface_MTD"].to_numpy(float) / r_eq_fine))
    _mtd_mod = float(np.median(rf["mtd_over_r_predicted"]))
    log(
        f"  roughness reference column (**not a depth constraint**): model MTD/r p50 {_mtd_mod:.4f} vs table Surface_MTD/r p50 {_mtd_tab:.4f} ⇒ ratio {_mtd_mod / max(_mtd_tab, 1e-30):.3f}× (the convention gap needs separate calibration; morphology takes priority, so it is not used to infer depth)"
    )
    log(
        f"  re-solving weights: {len(pts_all)} sites, {len(obs.volume)} obstruction bodies, same sites and obstructions (convex Newton, shared implementation with the upstream solver)"
    )
    _p1 = int(iters) if phase1_iters is None else int(phase1_iters)
    res = None
    if weights_from:
        _wz = np.load(weights_from)
        w_new = np.asarray(_wz["weights"], float)
        v_new = np.asarray(_wz["free_volume"], float)
        if "cell_ids" not in _wz.files:
            raise SystemExit(
                f"{weights_from} has no `cell_ids` — without it, vanished cells cannot be detected (`present` would be all True and starvation would be **silently** recorded as 0). Both active artifacts (`result.npz` / `carve/room_weights.npz`) write this column; to substitute another npz, add `cell_ids` first."
            )
        cell_ids = np.asarray(_wz["cell_ids"], np.int64)
        if len(cell_ids) != len(w_new):
            raise SystemExit(
                f"{weights_from}: `cell_ids` has {len(cell_ids)} entries but `weights` has {len(w_new)} — they must correspond one-to-one (cell_ids are site ids), refusing to continue."
            )
        log(
            f"  ⏭ reusing solved weights {weights_from} (**no re-solve**): {len(w_new)} cells, realized volume total {v_new.sum():.6f} mm³"
        )
    else:
        res = solve_free_domain_weights(
            pts_all,
            w_all,
            plan["target"],
            obs,
            dom,
            max_iter=int(iters),
            tol=float(tol),
            verbose=True,
            log_every=1,
            n_threads=int(tess_threads),
            select_by="rms_rel",
            phase1_iters=_p1,
            max_trials=int(max_trials),
            jacobi_fallback=bool(jacobi_fallback),
            line_search_rel=bool(line_search_rel),
        )
        w_new = np.asarray(res.weights, float)
        v_new = np.asarray(res.free_volume, float)
    n_revive = 0
    if res is None:
        cell_ids = np.asarray(cell_ids, np.int64)
    else:
        cell_ids = np.asarray(res.cell_ids, np.int64)
    for _ in range(6):
        present = np.zeros(len(w_new), bool)
        present[cell_ids] = True
        miss = np.flatnonzero(~present)
        if not len(miss):
            break
        w_try = w_new.copy()
        w_try[miss] += 1.4 * np.power(
            np.maximum(plan["target"][miss], 1e-12), 2.0 / 3.0
        )
        w_try -= w_try.mean()
        fc_r = free_cells(pts_all, w_try, dom)
        cl_r = clip_cells(fc_r, obs, n_threads=int(tess_threads))
        v_r = np.zeros(len(w_new))
        v_r[fc_r.cell_ids] = cl_r.free_volume
        n_revive += 1
        log(
            f"  ⚠ zero-volume cell revival step {n_revive}: missing {len(miss)} → missing {len(w_new) - len(fc_r.cell_ids)}"
        )
        w_new, v_new, cell_ids = (w_try, v_r, np.asarray(fc_r.cell_ids, np.int64))
    present = np.zeros(len(w_new), bool)
    present[cell_ids] = True
    starve_ledger: dict = {
        "n_starved": 0,
        "starved_ids": [],
        "starved_pct": 0.0,
        "dropped_fine": 0,
    }
    if not present.all():
        _miss = np.flatnonzero(~present)
        _frac = len(_miss) / max(len(w_new), 1)
        starve_ledger["n_starved"] = int(len(_miss))
        starve_ledger["starved_ids"] = [int(v) for v in _miss[:64]]
        starve_ledger["starved_pct"] = float(_frac)
        if _frac > float(room_starve_tol):
            raise SystemExit(
                f"{len(_miss)} cells still have no vertices after the re-solve ({_miss[:8].tolist()} …) = {_frac:.4%}, **above tolerance {float(room_starve_tol):.4%}** — `build_rooms` would reject the whole run. Either add site margin to repair (`repair_starved` criterion 2R → floor), or widen explicitly with `--room-starve-tol` (widening **drops particles in those cells** and records them in the room ledger; it is not a silent removal)."
            )
        _fs = np.asarray(fine_sel, np.int64)
        _drop_mask = ~present[_fs]
        _drop = _fs[_drop_mask]
        starve_ledger["dropped_fine"] = int(len(_drop))
        starve_ledger["dropped_fine_ids"] = [int(v) for v in _drop[:64]]
        if len(_drop):
            log(
                f"  ⚠ after the room re-solve {len(_miss)} cells have no vertices ({_frac:.4%} ≤ tolerance {float(room_starve_tol):.4%}) ⇒ **explicitly dropping {len(_drop)} fine-end particles** (recorded in the room ledger `starved_ledger`, not silently removed)"
            )
        fine_sel = _fs[~_drop_mask]
    ok0 = v_new >= req_all * (1.0 - 1e-06)
    _xfer: dict = {
        "passes": 0,
        "moved_mm3": 0.0,
        "n_short_before": int((~ok0).sum()),
        "n_short_after": int((~ok0).sum()),
        "pairs": 0,
        "lower": "floor/eta_hat",
        "n_short_before_floor": int((v_new < floor_all * (1.0 - 1e-06)).sum()),
    }
    _best = (
        int(((v_new < req_all * (1.0 - 1e-06)) & (area_all > 0)).sum()),
        w_new.copy(),
        v_new.copy(),
        cell_ids.copy(),
        plan["target"].copy(),
    )
    for _pass in range(int(paste_passes)):
        _short = np.flatnonzero(v_new < req_all * (1.0 - 1e-06))
        if not len(_short):
            break
        if weights_from:
            log(
                f"  ⚠ concession needs a re-solve ({len(_short)} particles below floor/η̂) but --room-weights forbids re-solving: record it honestly rather than solving secretly here"
            )
            _xfer["n_short_after"] = int(len(_short))
            _xfer["skipped_no_solve"] = True
            break
        _fc = free_cells(pts_all, w_new, dom)
        _tr = _slack_only_transfer(
            plan["target"],
            floor_all,
            v_new,
            _fc.cell_ids,
            _fc.cell_ptr,
            _fc.face_adjacent,
            serve=area_all > 0,
            lower=req_all,
        )
        _moved, _pairs = (_tr["moved_mm3"], _tr["n_pairs"])
        if _moved <= 0.0:
            log(
                f"  ⚠ paste concession: {_tr['n_short']} particles below floor/η̂, but first-order neighbours' (tgt−floor/η̂)₊ is exhausted (unserved {_tr['n_unserved']}) ⇒ switching to site/cell repair"
            )
            break
        _extra = plan["target"] - req_all
        _resid = float(omega_spec) - float(req_all.sum())
        if _extra.sum() > 0.0:
            plan["target"] = req_all + _extra * (_resid / float(_extra.sum()))
        _xfer["passes"] = _pass + 1
        _xfer["moved_mm3"] += _moved
        _xfer["pairs"] += _pairs
        _r2 = solve_free_domain_weights(
            pts_all,
            w_new,
            plan["target"],
            obs,
            dom,
            max_iter=int(paste_iters),
            tol=float(tol),
            verbose=True,
            log_every=1,
            n_threads=int(tess_threads),
            select_by="rms_rel",
            phase1_iters=int(paste_iters),
        )
        w_new = np.asarray(_r2.weights, float)
        v_new = np.asarray(_r2.free_volume, float)
        cell_ids = np.asarray(_r2.cell_ids, np.int64)
        _after = int((v_new < req_all * (1.0 - 1e-06)).sum())
        log(
            f"  paste concession pass {_xfer['passes']}: moved {_moved:.4f} mm³ / {_pairs} pairs, cells still below floor/η̂ {_xfer['n_short_after']} → {_after} (Σtgt {plan['target'].sum():.6f} vs |Ω′| {float(omega_spec):.6f})"
        )
        _xfer["n_short_after"] = _after
        _n_fine = int(((v_new < req_all * (1.0 - 1e-06)) & (area_all > 0)).sum())
        if _n_fine < _best[0]:
            _best = (
                _n_fine,
                w_new.copy(),
                v_new.copy(),
                cell_ids.copy(),
                plan["target"].copy(),
            )
    if _best[0] < _xfer["n_short_after"]:
        w_new, v_new, cell_ids, plan["target"] = (
            _best[1],
            _best[2],
            _best[3],
            _best[4],
        )
        _xfer["n_short_after"] = _best[0]
        _xfer["restored_best"] = True
        log(
            f"  paste concession: ratchet rolled back to the best pass (fine-end below floor/η̂ {_best[0]} particles)"
        )
    ok = v_new >= floor_all * (1.0 - 1e-06)
    ok_req = v_new >= req_all * (1.0 - 1e-06)
    report = {
        "basis": "physical (texture room + area-weighted film)",
        "texture_target": str(texture_target),
        "curve_spectrum": dict(plan["spectrum"]),
        "beta_p50": float(np.median(rf["beta"])),
        "amplitude_p50": float(np.median(rf["amplitude"])),
        "psi_predicted_p50": float(np.median(rf["psi_predicted"])),
        "mtd_over_r_predicted_p50": float(np.median(rf["mtd_over_r_predicted"])),
        "mtd_over_r_table_p50": _mtd_tab,
        "mtd_model_over_table_ratio": float(_mtd_mod / max(_mtd_tab, 1e-30)),
        "cell_sum_fine_mm3": _cell_fine,
        "aggregate_sum_fine_mm3": _agg_fine,
        "paste_sum_fine_mm3": _paste,
        "paste_thickness_um": float(1000 * _paste / _a_sum),
        "surface_area_fine_mm2": _a_sum,
        "texture_reserve_sum_mm3": _reserve,
        "extra_film_sum_mm3": float(plan["extra_film_sum_mm3"]),
        "extra_film_um": float(plan["extra_film_um"]),
        "floor_sum_mm3": float(plan["floor_sum_mm3"]),
        "domain_volume_mm3": float(omega),
        "target_sum_mm3": plan["target_sum_mm3"],
        "n_target_capped": int(plan["n_capped"]),
        "n_capped_capacity": int(plan["n_capped_capacity"]),
        "cap_ratio": float(room_cap_ratio),
        "n_floor_kept": int(plan["n_floor_kept"]),
        "floor_req_sum_mm3": float(plan["floor_req_sum_mm3"]),
        "req_above_floor_sum_mm3": float(plan["req_above_floor_sum_mm3"]),
        "prune_mode": str(room_prune_mode),
        "prune_ratio": float(room_prune_ratio),
        "eta_hat_p10_p50_p90": None
        if eta_all is None
        else [float(v) for v in np.percentile(eta_all[fine_sel], [10, 50, 90])],
        "eta_hat_source": None if eta_all is None else str(ETA_HAT_SOURCE),
        "n_meeting_floor_req_fine": int((ok_req & (area_all > 0)).sum()),
        "n_short_of_floor_req_fine": int((~ok_req & (area_all > 0)).sum()),
        "weights_from": None if not weights_from else str(weights_from),
        "reused_weights_no_solve": bool(weights_from),
        "solve_iters": None if res is None else int(res.iters),
        "solve_phase1_iters": _p1,
        "solve_max_trials": int(max_trials),
        "solve_jacobi_fallback": bool(jacobi_fallback),
        "solve_line_search_rel": bool(line_search_rel),
        "solve_n_evaluate": None
        if res is None
        else int(sum((1 + int(h.get("n_trials", 0)) for h in res.history))),
        "solve_n_jacobi_fallback": None
        if res is None
        else int(sum((1 for h in res.history if h.get("jacobi_fallback")))),
        "solve_max_rel": None if res is None else float(res.max_rel),
        "solve_rms_rel": None if res is None else float(res.rms_rel),
        "solve_wall_s": None if res is None else float(res.wall_s),
        "n_meeting_floor": int(ok.sum()),
        "n_cells": int(len(floor_all)),
        "n_short_of_floor": int((~ok).sum()),
        "n_short_of_floor_fine": int((~ok & (area_all > 0)).sum()),
        "n_short_of_floor_mortar": int((~ok & (area_all <= 0)).sum()),
        "paste_transfer_passes": int(_xfer["passes"]),
        "paste_transfer_moved_mm3": float(_xfer["moved_mm3"]),
        "paste_transfer_pairs": int(_xfer["pairs"]),
        "n_short_before_paste_transfer": int(_xfer["n_short_before"]),
        "short_of_floor_solid_mm3": float(_floor_bare(z)[~ok & (area_all > 0)].sum()),
        "wall_s": time.time() - t0,
        "starved_ledger": starve_ledger,
    }
    log(
        (
            "  ⏭ no re-solve (reused weights): "
            if res is None
            else f"  re-solve complete: {res.iters} iterations (Jacobi {_p1} iteration cap), {report['solve_n_evaluate']} evaluations / {res.wall_s:.0f}s, max|ΔV|/V {res.max_rel:.3e}; "
        )
        + f"paste concession {_xfer['passes']} passes moved {_xfer['moved_mm3']:.4f} mm³ / {_xfer['pairs']} pairs, below floor/η̂: fine-end {report['n_short_of_floor_req_fine']} particles (was {_xfer['n_short_before']}) | below floor: fine-end {report['n_short_of_floor_fine']} particles + mortar {report['n_short_of_floor_mortar']} (no particles)"
    )
    if save_to:
        np.savez(
            save_to,
            weights=w_new,
            free_volume=v_new,
            floor=floor_all,
            target=plan["target"],
            floor_req=req_all,
            eta_hat=np.ones(len(floor_all)) if eta_all is None else eta_all,
            fine_sel=np.asarray(fine_sel, np.int64),
            cell_ids=np.asarray(cell_ids, np.int64),
        )
        log(f"  saving room weights → {save_to}")
    arrays = {
        "floor": floor_all,
        "floor_req": req_all,
        "eta_hat": eta_all,
        "area": area_all,
        "base": base_all,
        "thin_ratio": thin0,
        "free_volume": v_new,
        "target": plan["target"],
        "n_short_of_floor_req_fine": int(report["n_short_of_floor_req_fine"]),
        "n_short_of_floor_fine": int(report["n_short_of_floor_fine"]),
    }
    return (w_new, report, arrays)
