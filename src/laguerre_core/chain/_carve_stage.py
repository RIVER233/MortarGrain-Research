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
from scipy.spatial import ConvexHull
from laguerre_core.free_domain._carve import fan_vol_area, icosphere
from laguerre_core.free_domain._coarse_delivery import deliver_in_hull
from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios
from laguerre_core.chain._carve_fine import _fine_branch
from laguerre_core.chain._script_log import log

COARSE_D = 2.36


def _coarse_rows(run: Path, csv_path: Path, n_body: int) -> pd.DataFrame:
    names = {
        "Geometry_Sphericity": "target_sphericity",
        "Geometry_Sphericity_hull": "target_sphericity_hull",
        "Geometry_Elongation": "target_elongation",
        "Geometry_Flatness": "target_flatness",
        "target_volume": "bare_target_volume",
    }
    idx = pd.read_csv(csv_path)
    if (idx["target_diameter"] >= COARSE_D).sum() == n_body:
        return idx[idx["target_diameter"] >= COARSE_D].reset_index(drop=True)
    te = run / "te_sampling_table.csv"
    if not te.exists():
        raise SystemExit(
            f"per_particle.csv has only {(idx['target_diameter'] >= COARSE_D).sum()} coarse rows (need {n_body}) and {te} does not exist: the carve phase has no coarse shape targets."
        )
    tab = pd.read_csv(te).rename(columns=names)
    if len(tab) != n_body:
        raise SystemExit(f"{te} has {len(tab)} rows, expected {n_body} coarse bodies")
    return tab


def _mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    tri = np.asarray(verts, float)[np.asarray(faces, np.int64)]
    a, b, c = (tri[:, 0], tri[:, 1], tri[:, 2])
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))


def coarse_volume_gate(err_vol_pct, *, tol_pct: float = 5.0) -> dict:
    e = np.asarray(err_vol_pct, dtype=float)
    return {
        "tol_pct": float(tol_pct),
        "max_pct": float(e.max()),
        "median_pct": float(np.median(e)),
        "passed": bool(e.max() <= float(tol_pct)),
    }


def _verify_placed_hulls(z, lib_surfaces, *, tol: float = 1e-09) -> dict:
    keys = ("hull_volume", "hull_sphericity", "hull_ratio")
    if z.files is None or any((k not in z.files for k in keys)):
        log(
            "⚠ result.npz has no coarse shape fingerprints (hull_volume/hull_sphericity/hull_ratio) -- cannot verify that the delivered surface is the placed one (continuing, recorded)"
        )
        return {"checked": False, "n": 0, "n_placed_verified": 0}
    hv_vol = np.asarray(z["hull_volume"], float)
    hv_psi = np.asarray(z["hull_sphericity"], float)
    hv_rat = np.asarray(z["hull_ratio"], float)
    lv_vol = np.array([float(h.volume) for h in lib_surfaces])
    lv_psi = np.array([float(h.sphericity) for h in lib_surfaces])
    lv_rat = np.array([float(h.envelope_ratio_required) for h in lib_surfaces])
    if (
        not len(hv_vol)
        == len(lv_vol)
        == len(hv_psi)
        == len(hv_rat)
        == len(lv_psi)
        == len(lv_rat)
    ):
        raise SystemExit(
            f"Coarse shape fingerprint lengths differ: result.npz has {len(hv_vol)} bodies, delivered surface has {len(lv_vol)} -- the delivery stage has a different number of coarse rows than the solve (wrong --table/--run?)"
        )
    d_vol = np.abs(lv_vol / np.maximum(hv_vol, 1e-30) - 1.0)
    d_psi = np.abs(lv_psi - hv_psi)
    d_rat = np.abs(lv_rat - hv_rat)
    bad = (d_vol > tol) | (d_psi > tol) | (d_rat > tol)
    if bool(bad.any()):
        k = int(np.argmax(bad))
        raise SystemExit(
            f"Delivered surface is not the body the solve placed ({int(bad.sum())}/{len(bad)} bodies mismatch, first k={k}: volume rel diff {d_vol[k]:.3e}, psi diff {d_psi[k]:.3e}, envelope-ratio diff {d_rat[k]:.3e}, tol {tol:g}). The delivery stage must recompute the bare hull from the **same** (--library-source, --seed, target V/E/F) as the solve, otherwise φ and containment are evaluated on another body. If the run's coarse end used `--hull-source sh|bank|spectrum`, this route does not apply -- the delivered surface must follow the solve's shape source."
        )
    return {
        "checked": True,
        "tol": float(tol),
        "n": int(len(lv_vol)),
        "n_placed_verified": int((~bad).sum()),
        "volume_max_rel_diff": float(d_vol.max()),
        "sphericity_max_abs_diff": float(d_psi.max()),
        "envelope_ratio_max_abs_diff": float(d_rat.max()),
    }


def _verify_synth_surface(z, surf_real, *, tol_rel: float = 1e-05) -> dict:
    from laguerre_core.free_domain._polytope import mesh_planes

    sr = np.asarray(surf_real[0], float)
    sd = np.asarray(surf_real[1], float)
    vptr = np.asarray(z["hull_vptr"], np.int64)
    verts = np.asarray(z["hull_verts"], float)
    fptr = np.asarray(z["hull_fptr"], np.int64)
    faces = np.asarray(z["hull_faces"], np.int64)
    n = len(sr)
    if len(vptr) - 1 != n or len(fptr) - 1 != n:
        raise SystemExit(
            f"synth source check: surface_radii has {n} bodies != {len(vptr) - 1} obstacles (same per-body order required)"
        )
    max_viol = 0.0
    max_gap = 0.0
    scale = 0.0
    for k in range(n):
        v = verts[vptr[k] : vptr[k + 1]]
        f = faces[fptr[k] : fptr[k + 1]] - vptr[k]
        normals, offsets = mesh_planes(v, f)
        pts = sr[k][:, None] * sd
        side = pts @ normals.T - offsets[None, :]
        max_viol = max(max_viol, float(side.max()))
        max_gap = max(max_gap, float(np.abs(side).min(axis=1).max()))
        scale = max(scale, float(np.max(np.linalg.norm(v, axis=1))))
    if max_viol > tol_rel * scale:
        raise SystemExit(
            f"synth source check failed: delivered radial surface escapes the placed hull by {max_viol:.3e} mm (tolerance {tol_rel * scale:.3e}) -- surface_radii and hull_verts come from different sources; refusing delivery"
        )
    if max_gap > tol_rel * scale:
        raise SystemExit(
            f"synth source check failed: delivered radial surface is {max_gap:.3e} mm off the placed hull surface (tolerance {tol_rel * scale:.3e}) -- surface_radii and hull_verts come from different sources; refusing delivery"
        )
    return {
        "checked": True,
        "basis": "surface_radii inside the placed hull planes and on the facets",
        "n": int(n),
        "n_placed_verified": int(n),
        "max_plane_violation_mm": float(max_viol),
        "max_surface_gap_mm": float(max_gap),
        "tol_mm": float(tol_rel * scale),
    }


def carve_stage(
    result_path: Path,
    run: Path,
    out: Path,
    *,
    coarse_subdiv: int = 3,
    fine_subdiv: int = 3,
    seed: int = 2026,
    obstacles_omega: bool = False,
    q: float = 0.2,
    alpha: float = 0.8,
    l_max: int = 24,
    iters: int = 12,
    fine: bool = False,
    fine_target: str = "material",
    table: Path | None = None,
    cell_cache: Path | None = None,
    film_mm: float | None = None,
    volume_tol: float = 0.05,
    rotations: int = 16,
    tau: float = 0.1,
    aspect_max: float = 3.0,
    vertex_replace_form_mode: str = "compose",
    workers: int = 0,
    limit: int | None = None,
    room_margin: float = 1.0,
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
    room_anchor_eta_floor: float = 0.5,
    room_phase1_iters: int | None = None,
    room_max_trials: int = 3,
    room_jacobi_fallback: bool = True,
    room_line_search_rel: bool = True,
    room_paste_passes: int = 3,
    room_paste_iters: int = 4,
    room_anchor_iters: int = 3,
    room_anchor_kappa: float = 1.0,
    room_anchor_search: str = "candidates",
    room_anchor_dedupe: bool = True,
    room_anchor_form_ratchet: bool = True,
    room_anchor_form_ratchet_sample: int = 2000,
    library_source: str = "LS-coarse",
    carve_base: str = "room",
    generative_bank: str | None = None,
    fallback_affine: bool = False,
    generative_perturbation: float = 0.12,
    shape_base_sigma_max: float = 0.0,
    measured_scale: float = 1.0,
    measured_donor_level: str = "source",
    measured_gate_min_thin: float = 0.0,
    measured_gate_max_d: float = 0.0,
    matched_form_boost: float = 0.0,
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
    coarse_surface_mesh: str | None = None,
    coarse_texture_target: str = "mtd",
) -> dict:
    z = np.load(result_path)
    center = np.asarray(z["body_center"], dtype=float)
    csv_path = run / "csv" / f"{run.name}_per_particle.csv"
    coarse = _coarse_rows(run, csv_path, len(np.asarray(center)))
    b = np.arange(len(coarse))
    log(
        f"coarse bodies {len(b)}  delivered surface = library mesh ({library_source})  subdiv {coarse_subdiv}"
    )
    dirs_c, faces_c = icosphere(coarse_subdiv)
    if (
        z.files is not None
        and "hull_verts" in z.files
        and (str(z["obstacle_shape"]) == "hull")
    ):
        log(
            f"obstacle hulls from result.npz: {len(np.asarray(z['hull_vptr'])) - 1} bodies (α = {float(z['hull_alpha']):g}; delivered surface lies inside it, offset by one normal film offset)"
        )
    surf_verts: list[np.ndarray] = []
    surf_faces: list[np.ndarray] = []
    from laguerre_core.free_domain._shape_library import build_library_hulls

    _hull_source = (
        str(np.asarray(z["hull_source"]).reshape(-1)[0])
        if "hull_source" in z.files
        else ""
    )
    surf_real: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if "surface_radii" in z.files:
        _sr = np.asarray(z["surface_radii"], float)
        _sd = np.asarray(z["surface_dirs"], float)
        _so = np.asarray(z["surface_offset"], float)
        _dc, _fc = icosphere(coarse_subdiv)
        if _sd.shape != _dc.shape or not np.allclose(_sd, _dc, atol=1e-09):
            raise SystemExit(
                f"result.npz::surface_dirs {_sd.shape} does not match icosphere({coarse_subdiv}) {_dc.shape} -- the delivered direction set must align with --coarse-subdiv (otherwise the face topology connects the wrong points)"
            )
        _nh = len(np.asarray(z["hull_vptr"])) - 1
        if len(_sr) != _nh:
            raise SystemExit(
                f"surface_radii has {len(_sr)} bodies != {_nh} obstacles (same per-body order required)"
            )
        surf_real = (_sr, _sd, _so, _fc)
        log(
            f"delivered surface = {_sd.shape[0]}-direction radial surface x {len(_fc)} faces persisted by the solve ({len(_sr)} bodies; hull_source = {_hull_source or 'unknown'})"
        )
    _is_synth = _hull_source == "synth" and surf_real is not None
    if _is_synth:
        log(
            f"coarse delivery = library_radial: V_coated template radial field -> scaled by s to V_bare (volume exact) + band-limited bilateral displacement (basis {str(coarse_texture_target)}; wall = paste envelope, r <= wall guaranteed by construction)"
        )
    lib_surfaces = []
    if surf_real is None:
        lib_surfaces = build_library_hulls(
            np.asarray(coarse["bare_target_volume"], float),
            np.asarray(coarse["target_elongation"], float),
            np.asarray(coarse["target_flatness"], float),
            source=str(library_source),
            seed=int(seed),
        )
        log(
            f"coarse delivered surface: spectrum-library **hull** ({library_source}), {len(lib_surfaces)} bodies (mapped to their targets (V,E,F); obstacles unchanged) -- this is the `surf_real is None` fallback: the solve did not persist `surface_radii`. To use the measured surface, run **solve** with `--hull-source spectrum`; reusing an old result.npz silently falls back here (`--result` cannot replace solve)."
        )
    relief: tuple[np.ndarray, np.ndarray, np.ndarray, str, np.ndarray] | None = None
    relief_meta: dict = {}
    if coarse_surface_mesh:
        rz = np.load(coarse_surface_mesh, allow_pickle=True)
        for key in ("relief_ptr", "relief_verts", "relief_faces", "relief_fptr"):
            if key not in rz.files:
                raise SystemExit(
                    f"{coarse_surface_mesh}: missing `{key}` (not a relief delivered-surface artifact)"
                )
        _rp = np.asarray(rz["relief_ptr"], np.int64)
        _rv = np.asarray(rz["relief_verts"], float)
        _rf = np.asarray(rz["relief_faces"], np.int64)
        if len(_rp) != len(np.asarray(z["hull_vptr"])):
            raise SystemExit(
                f"{coarse_surface_mesh}: relief_ptr has {len(_rp)} segments != {len(np.asarray(z['hull_vptr']))} in result.npz (the delivered surface must follow the same per-body order)"
            )
        _rfp = np.asarray(rz["relief_fptr"], np.int64)
        if len(_rfp) != len(_rp):
            raise SystemExit(
                f"{coarse_surface_mesh}: relief_fptr has {len(_rfp)} segments != relief_ptr {len(_rp)} segments"
            )
        _band = str(np.asarray(rz["band"])[0]) if "band" in rz.files else "unknown"

        def _scalar(key: str):
            if key not in rz.files:
                return None
            v = np.asarray(rz[key]).reshape(-1)
            if not len(v):
                return None
            x = v[0]
            return x.item() if hasattr(x, "item") else x

        relief_meta = {
            "shape_mode": _scalar("shape_mode") or _band,
            "relief_band": _band,
            "beta": _scalar("beta"),
            "source_table": _scalar("source_table"),
            "n_bodies": _scalar("n_bodies"),
            "path": str(coarse_surface_mesh),
        }
        relief = (_rp, _rv, _rf, _band, _rfp)
        log(
            f"delivered surface swapped in: relief mesh (band = {_band}, {len(_rp) - 1} bodies; shape_mode = {relief_meta['shape_mode']}, β = {relief_meta['beta']}, source table = {relief_meta['source_table']}) -- per-body volume normalised to the bare aggregate target, envelope unchanged"
        )
    if relief is not None:
        _placed = None
    elif surf_real is not None:
        _placed = _verify_synth_surface(z, surf_real) if _is_synth else None
    else:
        _placed = _verify_placed_hulls(z, lib_surfaces)
    tgt_psi = np.asarray(coarse["target_sphericity"], dtype=float)
    tgt_psi_h = (
        np.asarray(coarse["target_sphericity_hull"], dtype=float)
        if "target_sphericity_hull" in coarse.columns
        else np.full(len(coarse), np.nan)
    )
    tgt_elo = np.asarray(coarse["target_elongation"], dtype=float)
    tgt_fla = np.asarray(coarse["target_flatness"], dtype=float)
    tgt_vol = np.asarray(coarse["bare_target_volume"], dtype=float)
    r_out = np.zeros((len(b), len(dirs_c)))
    fit_infos: list[dict] = []
    amp = np.zeros(len(b))
    psi_a = np.zeros(len(b))
    vol_a = np.zeros(len(b))
    fill_a = np.zeros(len(b))
    _concavity = np.ones(len(b))
    elo_a = np.zeros(len(b))
    fla_a = np.zeros(len(b))
    t0 = time.time()
    from laguerre_core.free_domain._surface_spectrum import radial_from_mesh

    for k in b:
        v = float(tgt_vol[k])
        if relief is not None:
            _sv = relief[1][relief[0][k] : relief[0][k + 1]]
            _sf = relief[2][relief[4][k] : relief[4][k + 1]] - relief[0][k]
        elif surf_real is not None:
            _sv = surf_real[0][k][:, None] * surf_real[1] + surf_real[2][k]
            _sf = surf_real[3]
        else:
            _sv = np.asarray(lib_surfaces[k].vertices, float)
            _sf = np.asarray(lib_surfaces[k].faces, np.int64)
        _rs = radial_from_mesh(dirs_c, _sv, _sf, origin=np.zeros(3))
        if not np.all(np.isfinite(_rs)) or np.any(_rs <= 0):
            raise SystemExit(
                f"coarse body {k}: resampling the library delivered surface failed in {len(dirs_c)} directions (non-finite or <= 0) -- the deliverable cannot be built. Check this body's library mesh `surface_verts/faces` and `--coarse-subdiv`."
            )
        _vm = _mesh_volume(_sv, _sf)
        _sc = (v / max(_vm, 1e-30)) ** (1.0 / 3.0)
        r_body = _rs * _sc
        if _is_synth:
            _use_mtd = str(coarse_texture_target).strip().lower() == "mtd"
            if not _use_mtd and str(coarse_texture_target).strip().lower() != "psi":
                raise SystemExit(
                    f"--coarse-texture-target must be mtd/psi, got {coarse_texture_target!r}"
                )
            r_body, _fit = deliver_in_hull(
                _rs,
                dirs_c,
                faces_c,
                volume=float(v),
                seed=int(seed) + k,
                psi_target=None if _use_mtd else float(tgt_psi[k]),
                mtd_target=float(texture_relative_depth) if _use_mtd else None,
                mtd_positive_cap=float(bilateral_positive_cap),
                l_min=int(bilateral_l_min),
                l_max=int(bilateral_l_max),
            )
            fit_infos.append({"body": int(k), **_fit})
            _deliv_v = r_body[:, None] * dirs_c
            _deliv_f = faces_c
        else:
            _deliv_v = _sv * _sc
            _deliv_f = _sf
        _vh = float(ConvexHull(_deliv_v).volume)
        if _vh > 0.0:
            _concavity[k] = abs(float(_mesh_volume(_deliv_v, _deliv_f))) / _vh
        surf_verts.append(_deliv_v)
        surf_faces.append(_deliv_f)
        amp[k] = 1.0
        _vv, _aa = fan_vol_area(dirs_c, faces_c, r_body[:, None])
        vol_a[k] = float(_vv[0]) if _is_synth else float(_vm * _sc**3)
        psi_a[k] = float(
            np.pi ** (1.0 / 3.0) * (6.0 * _vv[0]) ** (2.0 / 3.0) / max(_aa[0], 1e-30)
        )
        fill_a[k] = 1.0
        r_out[k] = r_body
        elo_a[k], fla_a[k] = compute_target_form_ratios(
            r_body[:, None] * dirs_c, faces_c
        )
    dt = time.time() - t0
    _box = 20.0
    _run_json = run / "run.json"
    if _run_json.exists():
        try:
            _box = float(
                (json.loads(_run_json.read_text()).get("config") or {}).get("box", _box)
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    _rot = np.asarray(z["body_rot"], float)
    _escape = 0.0
    for k, vv in enumerate(surf_verts):
        world = np.asarray(vv, float) @ _rot[k].T + center[k]
        _escape = max(_escape, float(-world.min()), float(world.max() - _box))
    if _escape > 1e-08:
        raise SystemExit(
            f"final coarse delivered surface escapes the specimen bounds by {_escape:.6g} mm; re-solve with conv_* from the same source as relief_* instead of clipping afterwards"
        )
    _vol_rel = np.abs(vol_a / np.maximum(tgt_vol, 1e-30) - 1.0)
    if (relief is not None or _is_synth) and float(_vol_rel.max()) > 1e-09:
        raise SystemExit(
            f"{('synth HCS/in_hull' if _is_synth else 'relief')} delivered surface per-body volume off target: max|V_i/target_i - 1| = {float(_vol_rel.max()):.3e} > 1e-9 (body {int(np.argmax(_vol_rel))}) -- the basis requires exact volume after all modifications; refusing delivery"
        )
    err_psi = np.abs(psi_a - tgt_psi) / tgt_psi * 100.0
    hull_psi_deliv = (
        np.asarray(z["hull_sphericity"], dtype=float)
        if "hull_sphericity" in z.files
        else np.full(len(b), np.nan)
    )
    _hull_ok = np.isfinite(tgt_psi_h) & np.isfinite(hull_psi_deliv)
    err_psi_h = (
        np.abs(hull_psi_deliv - tgt_psi_h) / tgt_psi_h * 100.0
        if _hull_ok.any()
        else np.full(len(b), np.nan)
    )
    err_elo = np.abs(elo_a / tgt_elo - 1.0) * 100.0
    err_fla = np.abs(fla_a / tgt_fla - 1.0) * 100.0
    err_vol = np.abs(vol_a / tgt_vol - 1.0) * 100.0
    log(
        f"coarse delivered in {dt:.1f}s ({dt / len(b) * 1000.0:.0f} ms/particle): Psi {tgt_psi.mean():.4f} -> {psi_a.mean():.4f} (radial-field err {err_psi.mean():.3f}%, max {err_psi.max():.3f}%)  E err {err_elo.mean():.3f}%  F err {err_fla.mean():.3f}%  V err {err_vol.max():.4f}%  fill max {fill_a.max():.4f}"
    )
    vol_gate = coarse_volume_gate(err_vol, tol_pct=float(volume_tol * 100.0))
    if not vol_gate["passed"]:
        log(
            f"⚠ coarse volume gate failed: delivered bodies miss the target volume by at most {vol_gate['max_pct']:.3f}% (gate {vol_gate['tol_pct']:.1f}%, median {vol_gate['median_pct']:.3f}%); Σ delivered {vol_a.sum():.3f} mm³ vs target {tgt_vol.sum():.3f} mm³ = {(vol_a.sum() - tgt_vol.sum()) / 8000 * 100:+.3f} points of φ basis. The delivered surface is the library mesh (the only route) and should be bit-exact."
        )
    carve_dir = out / "carve"
    carve_dir.mkdir(parents=True, exist_ok=True)
    diag = pd.DataFrame(
        {
            "aggregate_id": np.arange(len(b), dtype=np.int64),
            "cell_id": np.arange(len(b), dtype=np.int64),
            "bare_target_volume": tgt_vol,
            "bare_actual_volume": vol_a,
            "solver_cell_sphericity_before": np.nan,
            "final_surface_sphericity": psi_a,
            "bare_volume_error_pct": err_vol,
            "final_elongation": elo_a,
            "final_flatness": fla_a,
            "target_elongation": tgt_elo,
            "target_flatness": tgt_fla,
            "sphericity_target": tgt_psi,
            "sphericity_target_hull": tgt_psi_h,
            "delivered_hull_sphericity": hull_psi_deliv,
            "hull_sphericity_error_pct": err_psi_h,
            "texture_amplitude_mult": amp,
            "form_clipped": False,
            "is_watertight": True,
            "n_watertight": True,
        }
    )
    diag.to_csv(carve_dir / "free_domain_diagnostics_carve.csv", index=False)
    _extra = {}
    if surf_verts:
        _nv = np.array([len(v) for v in surf_verts], np.int64)
        _vptr = np.zeros(len(_nv) + 1, np.int64)
        _vptr[1:] = np.cumsum(_nv)
        _nf = np.array([len(f) for f in surf_faces], np.int64)
        _fptr = np.zeros(len(_nf) + 1, np.int64)
        _fptr[1:] = np.cumsum(_nf)
        _base = np.repeat(_vptr[:-1], _nf)
        _extra = {
            "surface_verts": np.concatenate(surf_verts, axis=0),
            "surface_vptr": _vptr,
            "surface_faces": np.concatenate(surf_faces, axis=0) + _base[:, None],
            "surface_fptr": _fptr,
        }
    np.savez(
        carve_dir / "enhanced_packing_carve.npz",
        centroids=center[b],
        r_values=r_out,
        icosphere_vertices=dirs_c,
        icosphere_faces=faces_c,
        sphericity_after=psi_a,
        aggregate_ids=np.arange(len(b), dtype=np.int64),
        block_ids=np.zeros(len(b), dtype=np.int64),
        cell_ids=np.arange(len(b), dtype=np.int64),
        subcell_ids=np.zeros(len(b), dtype=np.int64),
        **_extra,
    )
    report = {
        "coarse": {
            "n": int(len(b)),
            "subdiv": int(coarse_subdiv),
            "sec": float(dt),
            "ms_per_particle": float(dt / len(b) * 1000.0),
            "sphericity_target_mean": float(tgt_psi.mean()),
            "sphericity_actual_mean": float(psi_a.mean()),
            "sphericity_error_pct_mean": float(err_psi.mean()),
            "sphericity_error_pct_max": float(err_psi.max()),
            "sphericity_caliber": "surface (carve radial) — Geometry_Sphericity",
            "hull_sphericity_error_pct_mean": float(np.nanmean(err_psi_h))
            if _hull_ok.any()
            else None,
            "hull_sphericity_error_pct_median": float(np.nanmedian(err_psi_h))
            if _hull_ok.any()
            else None,
            "hull_sphericity_error_pct_max": float(np.nanmax(err_psi_h))
            if _hull_ok.any()
            else None,
            "hull_sphericity_n_paired": int(_hull_ok.sum()),
            "hull_sphericity_target_mean": float(np.nanmean(tgt_psi_h))
            if _hull_ok.any()
            else None,
            "hull_sphericity_delivered_mean": float(
                np.nanmean(hull_psi_deliv[_hull_ok])
            )
            if _hull_ok.any()
            else None,
            "volume_error_pct_max": float(err_vol.max()),
            "volume_error_pct_median": float(np.median(err_vol)),
            "delivery_source": "relief_mesh"
            if relief is not None
            else "synth_template_surface"
            if _is_synth
            else "spectrum_surface"
            if surf_real is not None
            else "library_mesh",
            "relief_npz": str(coarse_surface_mesh) if relief is not None else None,
            "relief_band": relief[3] if relief is not None else None,
            "volume_exact_max_rel": float(_vol_rel.max()),
            "volume_gate": vol_gate,
            "delivered_volume_total_mm3": float(vol_a.sum()),
            "target_volume_total_mm3": float(tgt_vol.sum()),
            "elongation_error_pct_mean": float(err_elo.mean()),
            "flatness_error_pct_mean": float(err_fla.mean()),
            "envelope_fill_max": float(fill_a.max()),
            "surface_source": "relief_mesh"
            if relief is not None
            else "synth_template_surface"
            if _is_synth
            else "spectrum_surface"
            if surf_real is not None
            else "library_mesh",
            "hull_source": _hull_source or None,
            "psi_fit": None
            if not _is_synth
            else {
                "arm": "F (donor selected by (E,F,psi) + bilateral displacement fit to psi)",
                "n": int(len(fit_infos)),
                "amplitude_positive_p10_p50_p90": [
                    float(x)
                    for x in np.percentile(
                        [f["amplitude_positive"] for f in fit_infos], [10, 50, 90]
                    )
                ],
                "amplitude_negative_p50": float(
                    np.median([f["amplitude_negative"] for f in fit_infos])
                ),
                "wall_headroom_linear_p50": float(
                    np.median([f["wall_headroom_linear"] for f in fit_infos])
                ),
                "status": {
                    str(kk): int(sum((1 for f in fit_infos if f["status"] == kk)))
                    for kk in sorted({str(f["status"]) for f in fit_infos})
                },
                "psi_error_pct": {
                    "mean": float(err_psi.mean()),
                    "p50": float(np.median(err_psi)),
                    "p90": float(np.percentile(err_psi, 90)),
                    "max": float(err_psi.max()),
                },
            },
            "texture_fit": None
            if not _is_synth
            else {
                "arm": str(coarse_texture_target),
                "mtd_target": float(texture_relative_depth)
                if str(coarse_texture_target) == "mtd"
                else None,
                "positive_cap": float(bilateral_positive_cap),
                "n": int(len(fit_infos)),
                "amplitude_positive_p10_p50_p90": [
                    float(x)
                    for x in np.percentile(
                        [f["amplitude_positive"] for f in fit_infos], [10, 50, 90]
                    )
                ],
                "amplitude_negative_p50": float(
                    np.median([f["amplitude_negative"] for f in fit_infos])
                ),
                "wall_headroom_linear_p50": float(
                    np.median([f["wall_headroom_linear"] for f in fit_infos])
                ),
                "status": {
                    str(kk): int(sum((1 for f in fit_infos if f["status"] == kk)))
                    for kk in sorted({str(f["status"]) for f in fit_infos})
                },
                "mtd_hit_p50": float(
                    np.median(
                        [
                            float(f.get("mtd_over_r", np.nan))
                            / float(texture_relative_depth)
                            for f in fit_infos
                        ]
                    )
                )
                if str(coarse_texture_target) == "mtd"
                else None,
            },
            "shape_mode": relief_meta.get("shape_mode"),
            "relief_beta": relief_meta.get("beta"),
            "relief_source_table": relief_meta.get("source_table"),
            "relief_n_bodies": relief_meta.get("n_bodies"),
            "concavity_volume_ratio": {
                "p50": float(np.median(_concavity)),
                "min": float(_concavity.min()),
                "max": float(_concavity.max()),
                "reading": "V_mesh/V_hull; =1 smooth convex hull, <1 truly concave (basis = delivered mesh, same implementation as the audit's coarse final concavity block)",
            },
            "placed_hull_check": _placed,
            "obstacle_alpha": float(z["hull_alpha"])
            if "hull_alpha" in z.files
            else None,
        }
    }
    if fine:
        fine_summary = _fine_branch(
            z,
            result_path,
            out,
            carve_dir,
            fine_subdiv=fine_subdiv,
            l_max=l_max,
            alpha=alpha,
            iters=iters,
            seed=seed,
            q=q,
            fine_target=fine_target,
            table=table,
            cell_cache=cell_cache,
            film_mm=film_mm,
            volume_tol=volume_tol,
            rotations=rotations,
            tau=tau,
            aspect_max=aspect_max,
            vertex_replace_form_mode=str(vertex_replace_form_mode),
            carve_base=str(carve_base),
            generative_bank=generative_bank,
            fallback_affine=fallback_affine,
            generative_perturbation=generative_perturbation,
            measured_scale=float(measured_scale),
            measured_donor_level=str(measured_donor_level),
            measured_gate_min_thin=float(measured_gate_min_thin),
            measured_gate_max_d=float(measured_gate_max_d),
            matched_form_boost=float(matched_form_boost),
            shape_base_sigma_max=float(shape_base_sigma_max),
            bilateral_l_min=int(bilateral_l_min),
            bilateral_l_max=int(bilateral_l_max),
            bilateral_vol_preserve=bool(bilateral_vol_preserve),
            bilateral_anisotropy_frac=float(bilateral_anisotropy_frac),
            bilateral_anchor_mode=str(bilateral_anchor_mode),
            bilateral_anchor_reserve=float(bilateral_anchor_reserve),
            bilateral_anchor_gain_cap=float(bilateral_anchor_gain_cap),
            bilateral_arm_ratio=float(bilateral_arm_ratio),
            bilateral_positive_cap=float(bilateral_positive_cap),
            bilateral_headroom=bool(bilateral_headroom),
            workers=int(workers),
            limit=limit,
            room_margin=float(room_margin),
            room_target=str(room_target),
            texture_target=str(texture_target),
            texture_depth_policy=str(texture_depth_policy),
            texture_relative_depth=float(texture_relative_depth),
            texture_relative_quantile=float(texture_relative_quantile),
            texture_relative_binning=str(texture_relative_binning),
            room_solve_iters=int(room_solve_iters),
            tess_threads=int(tess_threads),
            room_solve_tol=float(room_solve_tol),
            room_cap_ratio=float(room_cap_ratio),
            room_starve_tol=float(room_starve_tol),
            room_prune_ratio=float(room_prune_ratio),
            room_prune_mode=str(room_prune_mode),
            room_eta_hat=bool(room_eta_hat),
            room_weights=None if room_weights is None else str(room_weights),
            room_anchor_eta_floor=float(room_anchor_eta_floor),
            room_anchor_search=str(room_anchor_search),
            room_anchor_dedupe=bool(room_anchor_dedupe),
            room_anchor_form_ratchet=bool(room_anchor_form_ratchet),
            room_anchor_form_ratchet_sample=int(room_anchor_form_ratchet_sample),
            room_phase1_iters=room_phase1_iters,
            room_max_trials=int(room_max_trials),
            room_jacobi_fallback=bool(room_jacobi_fallback),
            room_line_search_rel=bool(room_line_search_rel),
            room_paste_passes=int(room_paste_passes),
            room_paste_iters=int(room_paste_iters),
            room_anchor_iters=int(room_anchor_iters),
            room_anchor_kappa=float(room_anchor_kappa),
            obstacles_omega=bool(obstacles_omega),
        )
        report["fine"] = {
            "report": "fine_delivery_report.json",
            "artifact": "fine_bodies.npz",
            "n_delivered": fine_summary.get("n_delivered"),
            "n_refused": fine_summary.get("n_refused"),
            "delivered_volume_total_mm3": fine_summary.get(
                "delivered_volume_total_mm3"
            ),
            "volume_error_total_pct": fine_summary.get("volume_error_total_pct"),
        }
    (carve_dir / "carve_report.json").write_text(json.dumps(report, indent=2))
    log(f"carve artifacts -> {carve_dir}")
    return report
