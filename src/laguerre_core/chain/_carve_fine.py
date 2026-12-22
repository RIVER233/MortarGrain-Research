from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.free_domain._solve_artifact import floor_bare_from_npz
from laguerre_core.chain._carve_room import REUSE_ROOM_BASIS, _physical_room_solve
from laguerre_core.chain._script_log import log
from laguerre_core.chain._texture_amplitude import (
    DEPTH_BIN_EDGES_MM,
    RELATIVE_BINNINGS,
    binned_population_mtd_target,
    population_mtd_target,
    resolve_mtd_texture_amplitude,
)


def _fine_shape_targets(table: Path | None, slots: np.ndarray) -> pd.DataFrame:
    if table is None:
        raise SystemExit(
            "fine carve needs --table (the stage-2 sampling table): the shape targets (Psi, E, F) are not in the run's per_particle.csv.  The chain passes the command line's --table through automatically."
        )
    tbl = pd.read_csv(table)
    missing = np.setdiff1d(np.asarray(slots, np.int64), tbl["particle_id"].to_numpy())
    if len(missing):
        raise SystemExit(
            f"{len(missing)} fine_ids have no matching particle_id in the sampling table (e.g. {missing[:5].tolist()})"
        )
    return (
        tbl.set_index("particle_id")
        .loc[np.asarray(slots, np.int64)]
        .reset_index(drop=True)
    )


def fine_phase_table(deliv, fine_ids: np.ndarray) -> pd.DataFrame:
    ids = np.asarray(deliv.particle_ids, np.int64)
    fid = np.asarray(fine_ids, np.int64)
    cell_of = {int(p): int(c) for c, p in enumerate(fid) if p >= 0}
    refused = np.asarray(deliv.refused, bool)
    return pd.DataFrame(
        {
            "particle_id": ids,
            "cell_index": np.array([cell_of.get(int(p), -1) for p in ids], np.int64),
            "phase": np.full(len(ids), "aggregate"),
            "construction_status": np.where(refused, "failed", "constructed"),
            "refused": refused,
            "refuse_reason": np.asarray(deliv.refuse_reason).astype(str),
            "target_volume_mm3": np.asarray(deliv.target_volume, float),
            "delivered_volume_mm3": np.asarray(deliv.volume, float),
            "volume_error": np.asarray(deliv.volume_error, float),
            "thin_ratio": np.asarray(deliv.thin_ratio, float),
        }
    )


FORM_RATCHET_SAMPLE_SEED = 20261006


def form_ratchet_protocol(
    moved, k: int, judge, *, seed: int = FORM_RATCHET_SAMPLE_SEED
):
    moved = np.unique(np.asarray(moved, np.int64))
    n = int(moved.size)
    k = int(k)
    worse = np.zeros(n, dtype=bool)
    info = {
        "mode": "full",
        "sample_k": k,
        "sample_seed": int(seed),
        "n_form_sampled": 0,
        "n_form_screened": n,
    }
    if k <= 0 or n <= k:
        if n:
            worse = np.asarray(judge(moved), bool)
        return (worse, info)
    rng = np.random.default_rng(int(seed))
    pos = np.sort(rng.choice(n, size=k, replace=False))
    sample = moved[pos]
    worse_s = np.asarray(judge(sample), bool)
    info["n_form_sampled"] = k
    if not worse_s.any():
        info["mode"] = "sample-released"
        info["n_form_screened"] = k
        return (worse, info)
    info["mode"] = "sample-degraded-full"
    info["n_form_screened"] = n
    worse[pos] = worse_s
    rest = np.setdiff1d(moved, sample, assume_unique=True)
    if rest.size:
        worse[np.searchsorted(moved, rest)] = np.asarray(judge(rest), bool)
    return (worse, info)


def _fine_branch(
    z,
    result_path: Path,
    out: Path,
    carve_dir: Path,
    *,
    fine_subdiv: int,
    l_max: int,
    alpha: float,
    iters: int,
    seed: int,
    q: float,
    fine_target: str,
    table: Path | None,
    cell_cache: Path | None,
    film_mm: float | None,
    volume_tol: float,
    rotations: int,
    tau: float = 0.1,
    aspect_max: float = 3.0,
    vertex_replace_form_mode: str = "compose",
    vertex_replace_form_err: float = 0.15,
    workers: int = 0,
    limit: int | None = None,
    room_margin: float = 1.0,
    obstacles_omega: bool = False,
    room_target: str = "diagram",
    texture_target: str = "psi",
    texture_depth_policy: str = "fixed",
    texture_relative_depth: float = 0.04,
    texture_relative_quantile: float = 0.5,
    texture_relative_binning: str = "global",
    room_solve_iters: int = 40,
    tess_threads: int = 0,
    room_solve_tol: float = 0.005,
    room_cap_ratio: float = 3.0,
    room_starve_tol: float = 0.01,
    room_prune_ratio: float = 0.02,
    room_prune_mode: str = "local",
    room_eta_hat: bool = False,
    room_weights: str | None = None,
    room_phase1_iters: int | None = None,
    room_max_trials: int = 3,
    room_jacobi_fallback: bool = True,
    room_line_search_rel: bool = True,
    room_paste_passes: int = 3,
    room_paste_iters: int = 4,
    room_anchor_iters: int = 3,
    room_anchor_kappa: float = 1.0,
    room_anchor_eta_floor: float = 0.0,
    room_anchor_search: str = "candidates",
    room_anchor_dedupe: bool = True,
    room_anchor_form_ratchet: bool = True,
    room_anchor_form_ratchet_sample: int = 2000,
    carve_base: str = "room",
    generative_bank: str | None = None,
    fallback_affine: bool = False,
    generative_perturbation: float = 0.12,
    measured_radii: np.ndarray | None = None,
    measured_scale: float = 1.0,
    measured_gate_min_thin: float = 0.0,
    measured_gate_max_d: float = 0.0,
    matched_form_boost: float = 0.0,
    measured_donor_level: str = "source",
    shape_base_sigma_max: float = 0.0,
    bilateral_l_min: int = 4,
    bilateral_l_max: int = 10,
    bilateral_vol_preserve: bool = True,
    bilateral_anisotropy_frac: float = 0.8,
    bilateral_positive_cap: float = 0.08,
    bilateral_headroom: bool = True,
    bilateral_anchor_mode: str = "off",
    bilateral_anchor_reserve: float = 0.02,
    bilateral_anchor_gain_cap: float = 1.6,
    bilateral_arm_ratio: float = 0.0,
) -> dict:
    from laguerre_core.free_domain._carve import icosphere as _ico
    from laguerre_core.free_domain._fine_delivery import (
        build_rooms,
        canonical_carve_base,
        deliver_fine,
    )
    from laguerre_core.chain._fine_artifact import aspect_from_radii

    carve_base = canonical_carve_base(str(carve_base))
    fids = np.asarray(z["fine_ids"], dtype=np.int64)
    fine_sel = np.flatnonzero(fids >= 0)
    slots = fids[fine_sel]
    if limit is not None and 0 < int(limit) < len(fine_sel):
        fine_sel, slots = (fine_sel[: int(limit)], slots[: int(limit)])
        log(
            f"WARNING SMOKE --fine-limit={int(limit)}: delivering only the first {len(fine_sel)} particles (the product is a **partial delivery**: the ledger covers only this subset and must not be cited as a delivery ledger)"
        )
    if fine_target == "material" and "target_floor" not in z.files:
        raise SystemExit(
            f"--fine-target material needs `target_floor` in result.npz (the fine **material** volume), but {result_path.name} has no such field (a run older than the field).  Either use another result.npz or pass --fine-target cell explicitly and accept the cell caliber (which computes the aggregate fraction as 76 %% instead of 55 %%; do not pass it off as the material volume)."
        )
    tgt = np.asarray(
        z["target" if fine_target == "cell" else "target_floor"], dtype=float
    )[fine_sel]
    _bare_fine = np.asarray(floor_bare_from_npz(z), dtype=float)
    tgt_deliv = _bare_fine[fine_sel] if str(fine_target) != "cell" else tgt
    if str(texture_target) == "mtd" and str(room_target) != "physical":
        raise SystemExit(
            f"--texture-target=mtd requires --room-target=physical (currently {room_target}).  The geometric depth of `mtd` can only come from a physical room; with diagram it would be silently ignored => refusing to continue.  To keep the diagram room, pass --texture-target psi explicitly (the legacy line)."
        )
    shape = _fine_shape_targets(table, slots)
    dirs_f, faces_f = _ico(int(fine_subdiv))
    log(
        f"fine {len(fine_sel)} particles: room = exact geogram power cell, volume tolerance {volume_tol:.0%}, placement film thickness {('unlimited' if film_mm is None else f'{film_mm * 1000.0:.1f} μm')}, subdiv {fine_subdiv}"
    )
    t0 = time.time()
    pts_all = np.asarray(z["points"], float)
    w_all = np.asarray(z["weights"], float)
    margin_report = None
    room_report = None
    room_arrays: dict = {}
    texture_amplitude = None
    alpha_carve = float(alpha)
    alpha_report = None
    mtd_target_used = None
    texture_bin_report: dict | None = None
    _binning = str(texture_relative_binning).strip().lower()
    if _binning not in RELATIVE_BINNINGS:
        raise SystemExit(
            f"--texture-relative-binning must be one of {'/'.join(RELATIVE_BINNINGS)}, got {texture_relative_binning!r}"
        )
    if (
        _binning == "size_bin"
        and str(texture_depth_policy).strip().lower() != "population"
    ):
        raise SystemExit(
            f"--texture-relative-binning size_bin only applies under --texture-depth-policy population; it is {texture_depth_policy!r} now (fixed/per_particle are constant or per-particle targets, mutually exclusive with a per-bin scalar)."
        )
    _policy = str(texture_depth_policy).strip().lower()
    if _policy not in ("fixed", "population", "per_particle", "psi"):
        raise SystemExit(
            f"--texture-depth-policy must be fixed/population/per_particle/psi, got {texture_depth_policy!r}"
        )
    if (
        str(room_target) == "physical"
        and _policy != "psi"
        and (str(texture_target) != "none")
    ):
        if _policy == "fixed":
            _depth = float(texture_relative_depth)
            if not np.isfinite(_depth) or _depth <= 0.0:
                raise SystemExit(
                    f"--texture-relative-depth must be a positive finite number, got {texture_relative_depth!r}"
                )
            mtd_target_used = np.full(len(shape), _depth, float)
            _resolve_policy = "fixed"
        else:
            if "Surface_MTD" not in shape.columns:
                raise SystemExit(
                    f"--texture-depth-policy={_policy} needs the Surface_MTD column of the sampling table (the current table has none).  Use a table with that column, or pass --texture-depth-policy fixed (constant 0.04) / psi explicitly."
                )
            r_eq_t = (3.0 * tgt_deliv / (4.0 * np.pi)) ** (1.0 / 3.0)
            _mtd_rel = shape["Surface_MTD"].to_numpy(float) / r_eq_t
            if "target_diameter" in shape.columns:
                _diameter_mm = shape["target_diameter"].to_numpy(float)
                _diameter_axis = "target_diameter"
            else:
                _diameter_mm = (6.0 * np.asarray(tgt_deliv, float) / np.pi) ** (
                    1.0 / 3.0
                )
                _diameter_axis = "target_volume_equivalent"
            if _binning == "size_bin" and _policy == "population":
                mtd_target_used = binned_population_mtd_target(
                    _mtd_rel, _diameter_mm, quantile=float(texture_relative_quantile)
                )
                _resolve_policy = "per_particle"
                _q = float(np.clip(texture_relative_quantile, 0.0, 1.0))
                _finite_t = np.isfinite(_mtd_rel)
                _global_target = (
                    float(np.quantile(_mtd_rel[_finite_t], _q))
                    if _finite_t.any()
                    else 0.0
                )
                texture_bin_report = {
                    "edges_mm": [float(x) for x in DEPTH_BIN_EDGES_MM],
                    "diameter_axis": _diameter_axis,
                    "quantile": _q,
                    "fallback_global_target": _global_target,
                }
                for _i in range(len(DEPTH_BIN_EDGES_MM) - 1):
                    _lo, _hi = (DEPTH_BIN_EDGES_MM[_i], DEPTH_BIN_EDGES_MM[_i + 1])
                    _m = (
                        (_diameter_mm >= _lo)
                        & (_diameter_mm < _hi)
                        & np.isfinite(_diameter_mm)
                    )
                    _vals = _mtd_rel[_m & _finite_t]
                    _tag = f"{_lo:.2f}-{_hi:.2f}"
                    texture_bin_report[_tag] = {
                        "n": int(_m.sum()),
                        "target": float(np.quantile(_vals, _q))
                        if _vals.size
                        else _global_target,
                        "fallback_global": bool(_vals.size == 0),
                    }
            else:
                mtd_target_used = population_mtd_target(
                    _mtd_rel, float(texture_relative_quantile)
                )
                _resolve_policy = (
                    "per_particle" if _policy == "per_particle" else "population"
                )
        a_mtd, alpha_carve, alpha_report = resolve_mtd_texture_amplitude(
            mtd_target_used,
            shape["Geometry_Sphericity"].to_numpy(float),
            alpha=float(alpha),
            subdiv=int(fine_subdiv),
            l_max=int(l_max),
            q=float(q),
            seed=int(seed),
            log=log,
            depth_policy=_resolve_policy,
            relative_quantile=float(texture_relative_quantile),
        )
        texture_amplitude = a_mtd
        if _policy == "per_particle":
            mtd_target_used = _mtd_rel
    generated_initializers = None
    if generative_bank is not None:
        from laguerre_core.free_domain._carve import CarveTexture
        from laguerre_core.free_domain._generative_bank import GenerativeBank

        if texture_amplitude is None or carve_base not in (
            "room",
            "shape",
            "synth",
            "synth+shape",
        ):
            raise ValueError(
                "--generative-bank requires --texture-target mtd and a synthetic candidate route"
            )
        generated_initializers = GenerativeBank.load(
            generative_bank,
            CarveTexture(fine_subdiv, l_max=l_max, alpha=alpha_carve),
            q=q,
        )
    log(
        f"generative_bank={generative_bank or 'off'}; fallback_affine={fallback_affine} (resolved CLI/default); perturbation={(generative_perturbation if generative_bank else 'inactive')}; source={('CLI arguments' if generative_bank else 'default off; no bank provided')}; default off pending full-population validation"
    )
    _upstream_basis = (
        str(np.asarray(z["target_basis"]).reshape(-1)[0])
        if "target_basis" in z.files
        else ""
    )
    if (
        str(room_target) == "physical"
        and room_weights is None
        and (_upstream_basis in REUSE_ROOM_BASIS)
    ):
        room_weights = str(result_path)
        log(
            f"[delivery] upstream result.npz has target_basis={_upstream_basis} => take the room weights from it directly (**carve does not re-solve**)"
        )
    if str(room_target) == "physical" and room_weights is None:
        log(
            f"  WARNING upstream `target_basis`={_upstream_basis or '(missing)'} is not in {REUSE_ROOM_BASIS} => **this run must re-solve the room**.  Measured risk: the full fine population takes 974 s and hits the 40-round cap with rms 0.683 >> tol 5e-3, 518/82666 cells starve => `build_rooms` refuses the whole run; `--room-cap-ratio` is proven ineffective.  **The right fix is to make the solve side pass `--target-room physical`** (so `result.npz::target_basis` lands in `REUSE_ROOM_BASIS`); carve then degrades to a criterion swap plus bookkeeping and no longer re-solves.  Continuing only lets the refusal speak for itself."
        )
    if str(room_target) == "physical":
        _solid_fine = np.asarray(floor_bare_from_npz(z), float)[fine_sel]
        if float(np.abs(_solid_fine - np.asarray(tgt, float)).max()) < 1e-12:
            log(
                "  WARNING carve-side `solid_fine` is bit-identical to `tgt` (this should not happen) -- re-check `--fine-target`"
            )
        w_all, room_report, room_arrays = _physical_room_solve(
            z,
            pts_all,
            w_all,
            fine_sel,
            slots,
            _solid_fine,
            shape,
            omega=float(np.asarray(z["free_volume"], float).sum()),
            texture_target=str(texture_target),
            fine_subdiv=int(fine_subdiv),
            l_max=int(l_max),
            alpha=float(alpha_carve),
            q=float(q),
            iters=int(room_solve_iters),
            tess_threads=int(tess_threads),
            log=log,
            tol=float(room_solve_tol),
            room_cap_ratio=float(room_cap_ratio),
            room_starve_tol=float(room_starve_tol),
            room_prune_ratio=float(room_prune_ratio),
            room_prune_mode=str(room_prune_mode),
            eta_hat=bool(room_eta_hat),
            weights_from=room_weights,
            phase1_iters=room_phase1_iters,
            max_trials=int(room_max_trials),
            jacobi_fallback=bool(room_jacobi_fallback),
            line_search_rel=bool(room_line_search_rel),
            paste_passes=int(room_paste_passes),
            paste_iters=int(room_paste_iters),
            save_to=str(carve_dir / "room_weights.npz"),
        )
    elif float(room_margin) < 1.0:
        from laguerre_core.free_domain._fine_delivery import reweight_for_star_margin

        w_all, margin_report = reweight_for_star_margin(
            pts_all,
            w_all,
            fine_sel,
            tgt,
            kappa=float(room_margin),
            subdiv=int(fine_subdiv),
            iters=2,
            log=log,
        )
        log(
            f"room margin: kappa={room_margin:g} => star-limited {margin_report['history'][0]['n_star_limited']} -> {margin_report['n_star_limited']} particles, cell sum {margin_report['history'][0]['cell_sum_mm3']:.0f} -> {margin_report['history'][-1]['cell_sum_mm3']:.0f} mm³ (solver target ledger unchanged)"
        )
    rooms = build_rooms(
        pts_all,
        w_all,
        cache=str(cell_cache) if cell_cache else None,
        log=log,
        starve_tol=float(room_starve_tol),
    )
    log(
        f"geogram rooms ready (volume tolerance {volume_tol:.0%}) -- a crash after the next line is not geogram"
    )
    anchor_report = None
    if obstacles_omega:
        from laguerre_core.free_domain._fine_delivery import attach_omega_constraints
        from laguerre_core.chain._obstacle_check import obstacles_from_result

        log("Omega' anchors: obstacles_from_result start")
        _obs = obstacles_from_result(z)
        log("Omega' anchors: obstacles_from_result done")
        rooms = attach_omega_constraints(rooms, _obs, log=log, workers=int(workers))
        log("Omega' anchors: attach_omega_constraints done")
        _bad = np.asarray(rooms.obs_bad_anchor, bool)
        _n_bad = int(_bad.sum())
        _bad_pct = _n_bad / max(len(_bad), 1)
        if _n_bad:
            log(
                f"  WARNING cells whose Omega' room **cannot be built**: {_n_bad} / {len(_bad)} = {_bad_pct:.4%} (centroid inside the film body and unable to escape => room recorded as 0, delivery refuses; the thin ratio/centroid of these cells use the **global-domain** caliber, inconsistent with Omega')"
            )
        if _bad_pct > float(room_starve_tol):
            raise SystemExit(
                f"cells with an unbuildable Omega' room {_n_bad}/{len(_bad)} = {_bad_pct:.4%} exceed the tolerance {float(room_starve_tol):.4%} -- refusing the whole run.  Root cause: the delivery-side room vertices come from the **global-domain** power cells (`rooms.verts` is clipped only by the box), so a centroid can land inside the film body.  Two ways out: (1) make the seeds **explicitly avoid obstacle surfaces** (`place_fines_in_free_domain` now only guarantees that the hard-core sphere + film do not cross the boundary, while a power cell may cross that sphere); (2) switch the thin ratio/centroid/room to the Omega' caliber."
            )
        if int(room_anchor_iters) > 0:
            from laguerre_core.free_domain._fine_delivery import (
                improve_omega_anchors,
                repair_room_anchors,
            )

            log(
                f"Omega' anchors: full-library sweep start (room_anchor_iters={room_anchor_iters})"
            )
            _anchor0 = np.asarray(rooms.centroid, float).copy()
            _scene0 = {
                k: list(getattr(rooms, k)) for k in ("obs_n", "obs_d", "obs_groups")
            }
            _scene0["bad"] = np.asarray(rooms.obs_bad_anchor, bool).copy()
            if room_arrays:
                _floor_f = np.asarray(room_arrays["floor"], float)[fine_sel]
                if float(room_anchor_eta_floor) > 0.0:
                    _gate = np.asarray(rooms.volume, float)[
                        fine_sel
                    ] < _floor_f / float(room_anchor_eta_floor)
                    _m = np.flatnonzero(_gate)
                    log(
                        f"  WARNING anchor-repair candidates **use a filter** (eta_floor={room_anchor_eta_floor:g}): {int(_gate.sum())} / {len(fine_sel)} particles -- this does not guarantee no misses (see the code comment)"
                    )
                else:
                    _m = np.arange(len(fine_sel))
                    log(
                        f"  anchor-repair candidates: **full-library sweep** over {len(fine_sel)} particles (no suspect set => no misses; building the star field per particle is ~{len(fine_sel) * 0.00228:.0f}s/pass)"
                    )
                cells_anchor = np.asarray(fine_sel, np.int64)[_m]
                targets_anchor = _floor_f[_m]
            else:
                cells_anchor = np.asarray(fine_sel, np.int64)
                targets_anchor = np.asarray(tgt, float)
                log(
                    f"  WARNING anchor repair: the room mode is not physical (no floor/eta_hat ledger) => full-library sweep over {len(cells_anchor)} particles by material target (~{len(cells_anchor) * 0.00228:.0f}s/pass, one pass before and after)"
                )
            if len(cells_anchor):
                if str(room_anchor_search) == "candidates":
                    anchor_report = repair_room_anchors(
                        rooms,
                        _obs,
                        cells=cells_anchor,
                        targets=targets_anchor,
                        dirs=dirs_f,
                        faces=faces_f,
                        iters=int(room_anchor_iters),
                        batch=256,
                        workers=int(workers),
                        search_workers=int(workers),
                        search_dedupe=bool(room_anchor_dedupe),
                        log=log,
                    )
                else:
                    anchor_report = improve_omega_anchors(
                        rooms,
                        _obs,
                        cells=cells_anchor,
                        targets=targets_anchor,
                        dirs=dirs_f,
                        faces=faces_f,
                        kappa=float(room_anchor_kappa),
                        iters=int(room_anchor_iters),
                        log=log,
                    )
                anchor_report["n_fine"] = int(len(fine_sel))
                if room_arrays:
                    anchor_report["suspect_gate"] = (
                        "none (all fine cells)"
                        if float(room_anchor_eta_floor) <= 0.0
                        else f"v_cell < floor/{room_anchor_eta_floor:g} (heuristic, may miss)"
                    )
                    anchor_report["n_suspect"] = int(len(cells_anchor))
                anchor_report["form_ratchet"] = (
                    "star volume ratchet (per-particle revert on worsening); the **form (psi/E/F) ratchet is implemented** -- moving the anchor changes the carve origin, so every moved particle is delivered twice (new/old anchor) and psi/E/F are compared against the table; **revert on worsening**.  The default is **prior sampling K=2000, release the whole batch on 0 worse, escalate to the full set on any hit** (`--form-ratchet-sample`, 0 = full set).  Statistical caliber: with K=2000 and 0 worse, the 95 % upper bound on p is ~3/K = 1.5e-3, so at most ~59 of the remaining ~39,547 particles may slip through; the whole-run median gate (``FINE_MORPH_P50``) backstops afterwards (**a median gate is insensitive to a few worse particles**)."
                )
                _after = anchor_report.get(
                    "n_limited_after", anchor_report.get("star_limited_after")
                )
                _moved = None
                if bool(room_anchor_form_ratchet) and anchor_report.get(
                    "n_moved_anchor"
                ):
                    _moved = np.flatnonzero(
                        np.linalg.norm(
                            np.asarray(rooms.centroid, float) - _anchor0, axis=1
                        )
                        > 1e-09
                    )
                    _moved = np.intersect1d(_moved, np.asarray(cells_anchor, np.int64))
                if _moved is not None and _moved.size:
                    _t_form = time.time()

                    def _form_err(cells_now: np.ndarray) -> np.ndarray:
                        _pos = np.searchsorted(
                            np.asarray(fine_sel, np.int64), cells_now
                        )
                        _d = deliver_fine(
                            rooms=rooms,
                            cell_of=np.asarray(cells_now, np.int64),
                            dirs=dirs_f,
                            targets=np.asarray(tgt_deliv, float)[_pos],
                            elongation=shape["Geometry_Elongation"].to_numpy(float)[
                                _pos
                            ],
                            flatness=shape["Geometry_Flatness"].to_numpy(float)[_pos],
                            sphericity=shape["Geometry_Sphericity"].to_numpy(float)[
                                _pos
                            ],
                            particle_ids=np.asarray(slots, np.int64)[_pos],
                            subdiv=int(fine_subdiv),
                            l_max=int(l_max),
                            alpha=float(alpha_carve),
                            film_mm=film_mm,
                            volume_tol=float(volume_tol),
                            rotations=int(rotations),
                            seed=int(seed),
                            iters=int(iters),
                            q=float(q),
                            aspect_warn=float(tau),
                            workers=int(workers),
                            log=None,
                            texture_amplitude=None
                            if texture_amplitude is None
                            else np.asarray(texture_amplitude)[_pos],
                            mtd_over_r_target=None
                            if mtd_target_used is None
                            else np.asarray(mtd_target_used, float)[_pos],
                            carve_base=str(carve_base),
                            generative_bank=generated_initializers,
                            generative_perturbation=generative_perturbation,
                            shape_base_sigma_max=float(shape_base_sigma_max),
                            virtual_paste_cells=np.flatnonzero(
                                np.asarray(z["is_virtual"], bool)
                            ),
                            enforce_starve=False,
                        )
                        out = np.full(len(cells_now), np.inf)
                        ok = ~np.asarray(_d.refused, bool)
                        for got, want in (
                            (
                                np.asarray(_d.psi, float),
                                np.asarray(_d.target_psi, float),
                            ),
                            (
                                np.asarray(_d.elongation, float),
                                np.asarray(_d.target_elongation, float),
                            ),
                            (
                                np.asarray(_d.flatness, float),
                                np.asarray(_d.target_flatness, float),
                            ),
                        ):
                            e = np.abs(got / np.maximum(want, 1e-30) - 1.0)
                            out = np.where(ok, np.maximum(out, e), out)
                        out[~ok] = np.inf
                        return out

                    def _judge(cells: np.ndarray) -> np.ndarray:
                        _e_new = _form_err(cells)
                        _keep_new = {
                            int(c): (
                                rooms.obs_n[int(c)],
                                rooms.obs_d[int(c)],
                                rooms.obs_groups[int(c)],
                                bool(rooms.obs_bad_anchor[int(c)]),
                                np.asarray(rooms.centroid[int(c)], float).copy(),
                            )
                            for c in cells
                        }
                        for c in cells:
                            c = int(c)
                            rooms.obs_n[c] = _scene0["obs_n"][c]
                            rooms.obs_d[c] = _scene0["obs_d"][c]
                            rooms.obs_groups[c] = _scene0["obs_groups"][c]
                            rooms.obs_bad_anchor[c] = _scene0["bad"][c]
                            rooms.centroid[c] = _anchor0[c]
                        _e_old = _form_err(cells)
                        _w = (_e_new > _e_old + 1e-09) & np.isfinite(_e_old)
                        for c in cells[~_w]:
                            c = int(c)
                            (
                                rooms.obs_n[c],
                                rooms.obs_d[c],
                                rooms.obs_groups[c],
                                rooms.obs_bad_anchor[c],
                                rooms.centroid[c],
                            ) = _keep_new[c]
                        return _w

                    _worse_form, _proto = form_ratchet_protocol(
                        _moved, int(room_anchor_form_ratchet_sample), _judge
                    )
                    anchor_report["n_form_checked"] = int(_moved.size)
                    anchor_report["n_form_reverted"] = int(_worse_form.sum())
                    anchor_report["form_seconds"] = float(time.time() - _t_form)
                    anchor_report["form_ratchet_mode"] = _proto["mode"]
                    anchor_report["n_form_sampled"] = int(_proto["n_form_sampled"])
                    anchor_report["n_form_screened"] = int(_proto["n_form_screened"])
                    anchor_report["form_ratchet_sample_k"] = int(_proto["sample_k"])
                    anchor_report["form_ratchet_sample_seed"] = int(
                        _proto["sample_seed"]
                    )
                    _mode_txt = {
                        "full": f"full per-particle (K={_proto['sample_k']}; 0 = full)",
                        "sample-released": f"prior sample K={_proto['n_form_sampled']} (seed={_proto['sample_seed']}), 0 worse => **release the whole batch**",
                        "sample-degraded-full": f"prior sample K={_proto['n_form_sampled']} hit a worse particle => **escalate to the full per-particle set**",
                    }[_proto["mode"]]
                    log(
                        f"  form ratchet ({_mode_txt}): the {_moved.size} moved particles were judged on **both versions' psi/E/F against the table**, {_proto['n_form_screened']} actually evaluated => {int(_worse_form.sum())} worse particles reverted ({time.time() - _t_form:.0f}s)"
                    )
                log(
                    f"  anchor-repair ledger ({room_anchor_search}): of {len(cells_anchor)} particles screened, limited {anchor_report['n_limited']} -> {_after}, meeting {anchor_report.get('n_meeting_before')} -> {anchor_report.get('n_meeting_after')}; improved {anchor_report['n_improved']}, anchors moved {anchor_report['n_moved_anchor']}, reverted {anchor_report['n_worse_reverted']}, illegal candidates rejected {anchor_report.get('n_illegal_rejected')}; deficit {anchor_report['deficit_before_mm3']:.3f} -> {anchor_report['deficit_after_mm3']:.3f} mm³, {anchor_report['seconds']:.0f}s"
                    + (
                        f"; chosen candidates {anchor_report['choice_hist']}"
                        if anchor_report.get("choice_hist")
                        else ""
                    )
                )
    room_s = time.time() - t0
    t0 = time.time()
    if str(carve_base) == "measured" and measured_radii is None:
        from laguerre_core.free_domain._surface_spectrum import build_measured_radii

        _gate_mask = np.ones(len(tgt), dtype=bool)
        if float(measured_gate_min_thin) > 0.0:
            _thin_sel = np.asarray(rooms.thin_ratio, float)[fine_sel]
            _gate_mask = _thin_sel >= float(measured_gate_min_thin)
        if float(measured_gate_max_d) > 0.0:
            _d_sel = (6.0 * np.asarray(tgt, float) / np.pi) ** (1.0 / 3.0)
            _gate_mask &= _d_sel <= float(measured_gate_max_d)
        _n_gate = int(_gate_mask.sum())
        log(
            f"measured gate: {_n_gate}/{len(tgt)} particles selected (thin>={float(measured_gate_min_thin):.3f}, d<={float(measured_gate_max_d):.2f} mm); the rest fall back to the room base per particle => the refuse set does not grow"
        )
        if _n_gate == 0:
            log(
                "measured gate is empty => use the room base throughout (same as --carve-base room)"
            )
        log(
            f"measured base generation start: {_n_gate} particles (past geogram => a crash is not geogram)"
        )
        _t_mb = time.time()
        _e_in = shape["Geometry_Elongation"].to_numpy(float)
        _f_in = shape["Geometry_Flatness"].to_numpy(float)
        if float(matched_form_boost) > 1.0:
            from laguerre_core.free_domain._fine_delivery import (
                cell_form_ratios,
                cell_matched_form,
            )

            _e_out = np.empty_like(_e_in)
            _f_out = np.empty_like(_f_in)
            for _jj, _cell in enumerate(fine_sel):
                _e_c, _f_c = cell_form_ratios(
                    np.asarray(
                        rooms.verts[
                            rooms.vptr[int(_cell)] : rooms.vptr[int(_cell) + 1]
                        ],
                        float,
                    )
                )
                _e_out[_jj], _f_out[_jj] = cell_matched_form(
                    _e_in[_jj],
                    _f_in[_jj],
                    _e_c,
                    _f_c,
                    max_boost=float(matched_form_boost),
                )
            _raise_e = float(np.median(_e_out - _e_in))
            _raise_f = float(np.median(_f_out - _f_in))
            log(
                f"form-cell principal-axis match: raise target E median {_raise_e:+.3f}, F median {_raise_f:+.3f} (cap factor {float(matched_form_boost):.2f})"
            )
            _e_in, _f_in = (_e_out, _f_out)
        measured_radii = build_measured_radii(
            tgt[_gate_mask],
            _e_in[_gate_mask],
            _f_in[_gate_mask],
            shape["Geometry_Sphericity"].to_numpy(float)[_gate_mask],
            shape["matched_source"].astype(str).to_numpy()[_gate_mask],
            dirs=dirs_f,
            subdiv=int(fine_subdiv),
            seed=int(seed),
            donor_level=str(measured_donor_level),
            log=log,
        )
        _full = np.zeros((len(tgt), np.asarray(measured_radii).shape[1]), np.float32)
        _full[_gate_mask] = measured_radii
        measured_radii = _full
        log(
            f"measured base: {_n_gate} radial fields ready ({time.time() - _t_mb:.0f}s, donor level {measured_donor_level}, amplitude factor {float(measured_scale):.3f})"
        )
    if texture_amplitude is not None:
        log(
            "texture delivery: the global alpha/amplitude is only an initial guess; the actual base calibrates psi/MTD jointly, and synthetic candidates solve E/F/psi/MTD jointly"
        )
    deliv = deliver_fine(
        rooms=rooms,
        cell_of=fine_sel,
        dirs=dirs_f,
        targets=tgt_deliv,
        elongation=_e_in
        if str(carve_base) == "measured"
        else shape["Geometry_Elongation"].to_numpy(float),
        flatness=_f_in
        if str(carve_base) == "measured"
        else shape["Geometry_Flatness"].to_numpy(float),
        sphericity=shape["Geometry_Sphericity"].to_numpy(float),
        particle_ids=slots,
        subdiv=int(fine_subdiv),
        l_max=int(l_max),
        alpha=float(alpha_carve),
        film_mm=film_mm,
        volume_tol=float(volume_tol),
        rotations=int(rotations),
        seed=int(seed),
        iters=int(iters),
        q=float(q),
        aspect_warn=float(tau),
        aspect_max=float(aspect_max),
        vertex_replace_form_mode=str(vertex_replace_form_mode),
        vertex_replace_form_err=float(vertex_replace_form_err),
        workers=int(workers),
        log=log,
        texture_amplitude=texture_amplitude,
        mtd_over_r_target=mtd_target_used,
        carve_base=str(carve_base),
        generative_bank=generated_initializers,
        generative_perturbation=generative_perturbation,
        fallback_affine=fallback_affine,
        measured_radii=measured_radii,
        measured_scale=float(measured_scale),
        shape_base_sigma_max=float(shape_base_sigma_max),
        bilateral_l_min=int(bilateral_l_min),
        bilateral_l_max=int(bilateral_l_max),
        bilateral_vol_preserve=bool(bilateral_vol_preserve),
        bilateral_anisotropy_frac=float(bilateral_anisotropy_frac),
        bilateral_positive_cap=float(bilateral_positive_cap),
        bilateral_headroom=bool(bilateral_headroom),
        bilateral_anchor_mode=str(bilateral_anchor_mode),
        bilateral_anchor_reserve=float(bilateral_anchor_reserve),
        bilateral_anchor_gain_cap=float(bilateral_anchor_gain_cap),
        bilateral_arm_ratio=float(bilateral_arm_ratio),
        virtual_paste_cells=np.flatnonzero(np.asarray(z["is_virtual"], bool)),
    )
    if np.asarray(deliv.refused, bool).any():
        raise SystemExit(
            f"Aggregate population incomplete; material cannot be relabeled as paste: {deliv.particle_ids[np.asarray(deliv.refused, bool)].tolist()}"
        )
    _ok_d = ~np.asarray(deliv.refused, bool)
    if bool(_ok_d.any()):
        _rel_d = (
            np.asarray(deliv.volume, float)[_ok_d]
            / np.maximum(np.asarray(tgt_deliv, float)[_ok_d], 1e-30)
            - 1.0
        )
        _worst = float(np.abs(_rel_d).max())
        if _worst > 1e-08:
            _rel_all = (
                np.asarray(deliv.volume, float)
                / np.maximum(np.asarray(deliv.target_volume, float), 1e-30)
                - 1.0
            )
            _bad = np.flatnonzero(np.abs(_rel_all) > 1e-08)
            _fb = (
                np.asarray(deliv.fallback, bool)
                if deliv.fallback is not None
                else np.zeros(len(_rel_all), bool)
            )
            _desc = [
                "id={} rel={:+.3e} fallback={} reason={!r} arm={!r} raw={}".format(
                    int(deliv.particle_ids[i]),
                    float(_rel_all[i]),
                    bool(_fb[i]),
                    ""
                    if deliv.fallback_reason is None
                    else str(deliv.fallback_reason[i]),
                    "" if deliv.delivery_arm is None else str(deliv.delivery_arm[i]),
                    None
                    if deliv.raw_volume is None
                    else round(float(deliv.raw_volume[i]), 9),
                )
                for i in _bad[:8]
            ]
            raise SystemExit(
                f"delivery volume exactness gate failed: worst `V_deliv/V_target - 1` = {_worst:.4e} > 1e-8 ({len(_bad)} particles out of bounds).  First 8: {_desc}.  The morphology diagnostic tolerance volume_tol={float(volume_tol):.3f} must not mask a material shortfall.  The delivery target is{('bare aggregate volume' if str(fine_target) != 'cell' else 'cell volume')} (`--fine-target {fine_target}`); if the worst relative error is far above the tolerance, the target vector and the delivered body use different calibers (paste and bare aggregate mixed up)."
            )
    n = len(np.asarray(deliv.radii))
    demoted = np.zeros(n, bool)
    comp_loss = np.zeros(n)
    dtf = time.time() - t0
    summary = deliv.summary()
    if not summary["containment_ok"]:
        raise SystemExit(
            f"fine containment gate failed: LP residual max(n.x - d) = {summary['containment_residual_max_mm']:.3e} mm > 1e-6"
        )
    texture_bin_hit_probe = None
    if texture_bin_report is not None and mtd_target_used is not None:
        from laguerre_core.free_domain._morphometry import convex_hull_deficit

        _r = np.asarray(deliv.radii, float)
        _fallback = (
            np.asarray(deliv.fallback, bool)
            if deliv.fallback is not None
            else np.zeros(len(_r), bool)
        )
        _native = {int(i) for i in deliv.native_meshes or {}}
        _ok = ~np.asarray(deliv.refused, bool) & ~_fallback
        if _native:
            _ok &= np.array([i not in _native for i in range(len(_ok))], bool)
        _ok &= np.abs(_r).max(axis=1) > 0.0
        _idx = np.flatnonzero(_ok)
        if _idx.size > 512:
            _idx = _idx[np.round(np.linspace(0, _idx.size - 1, 512)).astype(int)]
        _hit: dict = {}
        _all_ratio = []
        for _b in range(len(DEPTH_BIN_EDGES_MM) - 1):
            _lo, _hi = (DEPTH_BIN_EDGES_MM[_b], DEPTH_BIN_EDGES_MM[_b + 1])
            _in = [
                _i
                for _i in _idx.tolist()
                if _lo <= float(_diameter_mm[_i]) < _hi and float(_mtd_rel[_i]) > 1e-09
            ]
            _ratios = [
                float(convex_hull_deficit(_r[_i], dirs_f, faces_f))
                / float(_mtd_rel[_i])
                for _i in _in
            ]
            if not _ratios:
                _hit[f"{_lo:.2f}-{_hi:.2f}"] = {
                    "n": 0,
                    "hit_median": None,
                    "hit_share_0p8_1p2": None,
                }
                continue
            _arr = np.asarray(_ratios, float)
            _hit[f"{_lo:.2f}-{_hi:.2f}"] = {
                "n": int(_arr.size),
                "hit_median": float(np.median(_arr)),
                "hit_share_0p8_1p2": float(np.mean((_arr >= 0.8) & (_arr <= 1.2))),
            }
            _all_ratio.extend(_arr.tolist())
        if _all_ratio:
            _arr = np.asarray(_all_ratio, float)
            _hit["ALL"] = {
                "n": int(_arr.size),
                "hit_median": float(np.median(_arr)),
                "hit_share_0p8_1p2": float(np.mean((_arr >= 0.8) & (_arr <= 1.2))),
            }
        texture_bin_hit_probe = {
            "basis": "delivered radial MTD / per-particle table Surface_MTD corrected r_eq (sampled)",
            "n_sample": int(len(_idx)),
            "bins": _hit,
        }
    aspect = aspect_from_radii(deliv.radii)
    from laguerre_core.free_domain._native_fallback import pack_meshes

    np.savez(
        carve_dir / "fine_bodies.npz",
        schema_version=np.int64(2),
        **pack_meshes(deliv.native_meshes or {}),
        fallback=deliv.fallback,
        fallback_reason=deliv.fallback_reason,
        fallback_amplitude=deliv.fallback_amplitude,
        fallback_source=deliv.fallback_source,
        native_allocations_json=json.dumps(deliv.native_allocations or {}),
        fallback_form_refinement_json=json.dumps(deliv.fallback_form_refinement or {}),
        centroids=deliv.centroids,
        radii=deliv.radii,
        aspect=aspect,
        demoted=demoted,
        compensate_loss=comp_loss,
        icosphere_vertices=dirs_f,
        icosphere_faces=faces_f,
        particle_ids=deliv.particle_ids,
        targets=deliv.target_volume,
        volume=deliv.volume,
        volume_error=deliv.volume_error,
        fit=deliv.fit,
        thin_ratio=deliv.thin_ratio,
        refused=deliv.refused,
        refuse_reason=deliv.refuse_reason,
        residual=deliv.residual,
        rotations=deliv.rotations,
        sphericity=deliv.psi,
        elongation=deliv.elongation,
        flatness=deliv.flatness,
        vertex_replaced=np.zeros(n, bool)
        if deliv.vertex_replaced is None
        else deliv.vertex_replaced,
        vertex_replace_lambda=np.full(n, np.nan)
        if deliv.vertex_replace_lambda is None
        else deliv.vertex_replace_lambda,
        vertex_replace_source=np.full(n, "", dtype="<U16")
        if deliv.vertex_replace_source is None
        else deliv.vertex_replace_source,
        vertex_replace_form_err=np.full(n, np.nan)
        if deliv.vertex_replace_form_err is None
        else deliv.vertex_replace_form_err,
        wall_contact_area_frac=np.full(n, np.nan)
        if deliv.wall_contact_area_frac is None
        else deliv.wall_contact_area_frac,
        envelope_vertex_contact_frac=np.full(n, np.nan)
        if deliv.envelope_vertex_contact_frac is None
        else deliv.envelope_vertex_contact_frac,
        target_sphericity=deliv.target_psi,
        target_elongation=deliv.target_elongation,
        target_flatness=deliv.target_flatness,
        refused_attempt=deliv.refused_attempt,
        raw_volume=None if deliv.raw_volume is None else deliv.raw_volume,
        fit_attempt=None if deliv.fit_attempt is None else deliv.fit_attempt,
        form_err=None if deliv.form_err is None else deliv.form_err,
        base_err=None if deliv.base_err is None else deliv.base_err,
        shrink_k=None if deliv.shrink_k is None else deliv.shrink_k,
        delivery_arm=np.full(n, "", dtype="<U20")
        if deliv.delivery_arm is None
        else deliv.delivery_arm,
        placement_shift_mm=np.full(n, np.nan)
        if deliv.placement_shift_mm is None
        else deliv.placement_shift_mm,
        placement_scale=np.full(n, np.nan)
        if deliv.placement_scale is None
        else deliv.placement_scale,
        texture_alpha=deliv.texture_alpha,
        generation_template=deliv.generation_template,
        generation_seed=deliv.generation_seed,
        fine_target=fine_target,
        volume_tol=float(volume_tol),
        tau=float(tau),
        aspect_max=float(aspect_max),
    )
    fine_phase_table(deliv, np.asarray(z["fine_ids"], np.int64)).to_csv(
        carve_dir / "fine_phase.csv", index=False
    )
    (carve_dir / "fine_delivery_report.json").write_text(
        json.dumps(
            {
                **summary,
                "room_build_s": room_s,
                "delivery_s": dtf,
                "ms_per_particle": dtf / max(len(fine_sel), 1) * 1000.0,
                "subdiv": int(fine_subdiv),
                "fine_target": fine_target,
                "film_mm": film_mm,
                "room_margin_kappa": float(room_margin),
                "room_margin": margin_report,
                "room_target": str(room_target),
                "room_target_report": room_report,
                "room_anchor_report": anchor_report,
                "texture_target": str(texture_target),
                "texture_depth_policy": str(texture_depth_policy),
                "texture_relative_depth": float(texture_relative_depth),
                "texture_relative_quantile": float(texture_relative_quantile),
                "texture_relative_binning": str(_binning),
                "texture_bin_targets": texture_bin_report,
                "texture_bin_hit_probe": texture_bin_hit_probe,
                "texture_mtd_target_used": None
                if mtd_target_used is None
                else {
                    "p10": float(np.quantile(mtd_target_used, 0.1)),
                    "p50": float(np.median(mtd_target_used)),
                    "p90": float(np.quantile(mtd_target_used, 0.9)),
                },
                "alpha_used": float(alpha_carve),
                "alpha_role": "initial_curve_slope"
                if texture_amplitude is not None
                else "fixed_slope",
                "texture_calibration": "actual_base_joint_depth_spectrum"
                if texture_amplitude is not None
                else "psi_only",
                "alpha_calibration": alpha_report,
                "obstacles_omega": bool(obstacles_omega),
                "tau": float(tau),
                "aspect_max": float(aspect_max),
                "vertex_replace": True,
                "vertex_replace_form_mode": str(vertex_replace_form_mode),
                "vertex_replace_form_err": float(vertex_replace_form_err),
                "vertex_replace_geometry": "volume_solved_laguerre_cell_intersect_omega_prime",
                "carve_base": str(carve_base),
                "generative_bank": generative_bank,
                "fallback_affine": bool(fallback_affine),
                "generative_bank_sha256": generated_initializers.digest
                if generated_initializers
                else None,
                "generative_perturbation": generative_perturbation
                if generative_bank
                else None,
                "shape_base_sigma_max": float(shape_base_sigma_max),
                "bilateral_l_min": int(bilateral_l_min),
                "bilateral_l_max": int(bilateral_l_max),
                "bilateral_vol_preserve": bool(bilateral_vol_preserve),
                "bilateral_anisotropy_frac": float(bilateral_anisotropy_frac),
                "bilateral_positive_cap": float(bilateral_positive_cap),
                "in_cell_texture_closure_mode": "isotropic"
                if str(carve_base) == "in_cell"
                else None,
                "in_cell_post_texture_form_fit": False
                if str(carve_base) == "in_cell"
                else None,
                "bilateral_native_mesh": False,
                "bilateral_headroom": bool(bilateral_headroom),
                "bilateral_anchor_mode": str(bilateral_anchor_mode),
                "bilateral_anchor_reserve": float(bilateral_anchor_reserve),
                "bilateral_anchor_gain_cap": float(bilateral_anchor_gain_cap),
                "bilateral_arm_ratio": float(bilateral_arm_ratio),
                "refused_particle_ids": deliv.particle_ids[deliv.refused].tolist(),
                "fine_phase_csv": "carve/fine_phase.csv",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    log(
        f"fine {dtf:.0f}s: delivered {summary['n_delivered']} / refused {summary['n_refused']} (material {summary['refused_material_mm3']:.3f} mm³ = {summary['refused_material_pct']:.3f}%); delivery volume error p50 {summary['volume_error_abs_p50_pct']:.4f}% max {summary['volume_error_abs_max_pct']:.4f}% <= {volume_tol * 100:.1f}%; containment residual {summary['containment_residual_max_mm']:.2e} mm"
    )
    return {
        **summary,
        "room_build_s": room_s,
        "delivery_s": dtf,
        "subdiv": int(fine_subdiv),
        "ms_per_particle": dtf / max(len(fine_sel), 1) * 1000.0,
    }
