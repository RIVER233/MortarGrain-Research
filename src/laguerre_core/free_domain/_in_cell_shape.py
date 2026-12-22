from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._affine_closure import (
    close_volume_isotropic,
    close_volume_wall_affine,
    close_within_wall_newton,
)
from laguerre_core.free_domain._affine_polytope import (
    _measure_form,
    affine_polytope_radial,
    cell_affine_basis,
    cell_affine_polytope_body,
    mesh_radial,
)
from laguerre_core.free_domain._bilateral_texture import (
    BilateralBasis,
    BilateralTextureSpec,
    _face_area_on_wall,
    bilateral_displace,
    vertex_volume_weights,
)
from laguerre_core.free_domain._carve import CarveResult, fan_vol_area
from laguerre_core.free_domain._morphometry import (
    adjacent_normal_angles,
    convex_hull_deficit,
    dihedral_angles,
    dihedral_sharp_share,
    hull_recess_stats,
)
from laguerre_core.free_domain._wall_envelope import (
    ANCHOR_DEFAULTS,
    cap_radial_arms,
    near_wall_share,
    room_logs,
    wall_filling_body,
    water_filling_extents,
)

__all__ = [
    "ANCHOR_DEFAULTS",
    "BilateralBasis",
    "BilateralTextureSpec",
    "adjacent_normal_angles",
    "affine_polytope_radial",
    "bilateral_displace",
    "build_in_cell_body",
    "cap_radial_arms",
    "cell_affine_basis",
    "cell_affine_polytope_body",
    "close_volume_isotropic",
    "convex_hull_deficit",
    "dihedral_angles",
    "dihedral_sharp_share",
    "hull_recess_stats",
    "mesh_radial",
    "near_wall_share",
    "room_logs",
    "vertex_volume_weights",
    "wall_filling_body",
    "water_filling_extents",
]


def _close_wall_affine_or_fallback(
    rooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    radii: np.ndarray,
    volume: float,
    anchor: np.ndarray,
    film_mm: float,
) -> tuple[np.ndarray, dict]:
    from laguerre_core.free_domain._fine_delivery import cell_frame

    vol_t = float(volume)
    obs = getattr(rooms, "obs_groups", None)
    has_obs = obs is not None and obs[int(cell)] is not None
    reason = ""
    if has_obs:
        reason = "obstacles"
    elif float(max(film_mm, 0.0)) > 0.0:
        reason = "film"
    if not reason:
        try:
            verts, _hf, normals, offsets = rooms.hull(int(cell))
            frame = cell_frame(np.asarray(verts, float))
            r_wa, candidate = close_volume_wall_affine(
                dirs,
                faces,
                np.asarray(radii, float),
                vol_t,
                normals=np.asarray(normals, float),
                offsets=np.asarray(offsets, float),
                anchor=np.asarray(anchor, float),
                frame=frame,
            )
        except Exception as exc:
            r_wa, candidate = (None, {"status": "error", "error": repr(exc)})
        if candidate.get("status") == "ok" and r_wa is not None:
            return (
                np.asarray(r_wa, float),
                {"fallback": False, "fallback_reason": "", "candidate": candidate},
            )
        reason = str(candidate.get("status", "infeasible"))
    r_iso, _iso = close_volume_isotropic(np.asarray(radii, float), vol_t, dirs, faces)
    return (r_iso, {"fallback": True, "fallback_reason": reason, "candidate": {}})


def _post_texture_form_fit(
    radii: np.ndarray,
    wall: np.ndarray,
    volume: float,
    target_e: float,
    target_f: float,
    dirs: np.ndarray,
    faces: np.ndarray,
    frame: np.ndarray,
    *,
    rounds: int = 2,
    tol: float = 0.015,
) -> tuple[np.ndarray, dict]:
    r0 = np.asarray(radii, float)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    wl = np.asarray(wall, float)
    target = np.array([max(float(target_e), 1.0), max(float(target_f), 1.0)], float)
    info = {
        "form_fit_mode": "bounded_post_texture",
        "form_fit_attempts": 0,
        "form_fit_error_before": float("nan"),
        "form_fit_error_after": float("nan"),
        "form_fit_improved": False,
    }
    if (
        r0.ndim != 1
        or r0.shape[0] != d.shape[0]
        or f.ndim != 2
        or (f.shape[1] != 3)
        or (not np.all(np.isfinite(r0)))
        or np.any(r0 <= 0.0)
        or (not np.all(np.isfinite(wl)))
        or np.any(wl <= 0.0)
        or (not np.all(np.isfinite(target)))
    ):
        return (r0, info)

    def residual(r: np.ndarray) -> np.ndarray | None:
        e, ff = _measure_form(np.asarray(r, float), d, f)
        got = np.array([float(e), float(ff)], float)
        if not np.all(np.isfinite(got)) or np.any(got <= 0.0):
            return None
        return np.log(got / target)

    def transform(r: np.ndarray, delta: np.ndarray) -> np.ndarray | None:
        gain = np.linalg.norm(
            d @ np.asarray(frame, float) * np.exp(np.asarray(delta, float))[None, :],
            axis=1,
        )
        trial = np.asarray(r, float) * gain
        closed, close_info = close_within_wall_newton(trial, wl, float(volume), d, f)
        ok = np.asarray(close_info.get("ok", [False]), bool)
        if closed is None or not ok.any():
            return None
        out = np.asarray(closed, float).reshape(-1)
        return out if np.all(np.isfinite(out)) and np.all(out > 0.0) else None

    current = r0.copy()
    current_res = residual(current)
    if current_res is None:
        return (r0, info)
    current_score = float(current_res @ current_res)
    info["form_fit_error_before"] = float(np.max(np.abs(current_res)))
    for _round in range(max(int(rounds), 0)):
        if float(np.max(np.abs(current_res))) <= float(tol):
            break
        jac = np.empty((2, 2), float)
        step = 0.025
        for k in range(2):
            delta = np.zeros(3, float)
            delta[k] = step
            delta[2] = -step
            probe = transform(current, delta)
            info["form_fit_attempts"] += 1
            if probe is None:
                jac[:, k] = 0.0
                continue
            probe_res = residual(probe)
            if probe_res is None:
                jac[:, k] = 0.0
                continue
            jac[:, k] = (probe_res - current_res) / step
        if not np.all(np.isfinite(jac)) or float(np.linalg.norm(jac)) <= 1e-10:
            break
        delta2 = np.asarray(np.linalg.lstsq(jac, -current_res, rcond=0.0001)[0], float)
        if not np.all(np.isfinite(delta2)):
            break
        delta2 = np.clip(delta2, -0.3, 0.3)
        for fraction in (1.0, 0.5):
            candidate = np.zeros(3, float)
            candidate[:2] = float(fraction) * delta2
            candidate[2] = -float(candidate[:2].sum())
            probe = transform(current, candidate)
            info["form_fit_attempts"] += 1
            if probe is None:
                continue
            probe_res = residual(probe)
            if probe_res is None:
                continue
            score = float(probe_res @ probe_res)
            if score < current_score:
                current, current_res, current_score = (probe, probe_res, score)
                info["form_fit_improved"] = True
                break
        else:
            break
    info["form_fit_error_after"] = float(np.max(np.abs(current_res)))
    return (current, info)


def build_in_cell_body(
    rooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    volume: float,
    target_e: float,
    target_f: float,
    spec: BilateralTextureSpec | None = None,
    *,
    seed: int,
    basis: BilateralBasis | None = None,
    anisotropy_frac: float = 0.8,
    form_mode: str = "fit",
    film_mm: float = 0.0,
    mtd_target: float | None = None,
    anchor_mode: str = "off",
    anchor_reserve: float = ANCHOR_DEFAULTS["reserve"],
    anchor_gain_cap: float = ANCHOR_DEFAULTS["gain_cap"],
    anchor_contact_scale: float = ANCHOR_DEFAULTS["contact_scale"],
    anchor_grid: int = ANCHOR_DEFAULTS["grid"],
    arm_ratio: float = 0.0,
    arm_rounds: int = ANCHOR_DEFAULTS["arm_rounds"],
    closure: str = "isotropic",
    texture_closure_mode: str = "isotropic",
    post_texture_form_fit: bool = False,
    form_fit_rounds: int = 2,
    form_fit_tol: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, dict] | None:
    spec = BilateralTextureSpec() if spec is None else spec
    spec.validate()
    basis = BilateralBasis.build(dirs, faces, spec) if basis is None else basis
    dirs = np.asarray(dirs, float)
    faces = np.asarray(faces, np.int64)
    anchor0 = np.asarray(rooms.centroid[int(cell)], float)
    wall0 = np.maximum(
        np.asarray(rooms.radial(int(cell), dirs, anchor0), float)
        - float(max(film_mm, 0.0)),
        0.0,
    )
    if float(arm_ratio) > 0.0:
        wall0 = cap_radial_arms(wall0, faces, float(arm_ratio), rounds=arm_rounds)
    budget = float(np.clip(anisotropy_frac, 0.0, 1.0))
    logs_fixed: np.ndarray | None = None
    info: dict = {"status": "geometry_short"}
    shape = None
    anchor = anchor0
    radii = None
    dinfo: dict = {"status": "no_texture", "amplitude_negative": 0.0}
    last_dinfo: dict = dict(dinfo)
    shape_first: np.ndarray | None = None
    info_first: dict | None = None
    anchored_mode = str(anchor_mode) == "wall"
    for _attempt in range(5):
        made = cell_affine_basis(
            rooms,
            int(cell),
            dirs,
            faces,
            volume,
            target_e,
            target_f,
            anisotropy_frac=budget,
            form_mode=form_mode,
            wall=wall0,
            logs_fixed=logs_fixed,
            anchor_mode=str(anchor_mode),
            anchor_reserve=float(anchor_reserve),
            anchor_gain_cap=float(anchor_gain_cap),
            anchor_contact_scale=float(anchor_contact_scale),
            anchor_grid=int(anchor_grid),
            arm_ratio=float(arm_ratio),
            arm_rounds=int(arm_rounds),
        )
        if made is None:
            return None
        shape, anchor, _hull_verts, lam_used, info = made
        if _attempt == 0:
            shape_first = np.asarray(shape, float).copy()
            info_first = dict(info)
        wall = np.maximum(
            np.asarray(rooms.radial(int(cell), dirs, anchor), float)
            - float(max(film_mm, 0.0)),
            0.0,
        )
        if float(arm_ratio) > 0.0:
            wall = cap_radial_arms(wall, faces, float(arm_ratio), rounds=arm_rounds)
        _try_r, dinfo_try = bilateral_displace(
            shape,
            wall,
            float(volume),
            basis,
            seed=int(seed),
            mtd_target=mtd_target,
            closure_mode=str(texture_closure_mode),
        )
        if (
            dinfo_try.get("status") == "ok"
            and float(dinfo_try.get("amplitude_negative", 0.0)) > 0.0
        ):
            radii, dinfo = (np.asarray(_try_r, float), dinfo_try)
            break
        last_dinfo = dinfo_try
        logs_fixed = np.asarray(info["fit_logs"], float)
        if budget <= 0.0:
            break
        budget *= 0.6
    if radii is None:
        if anchored_mode and shape_first is not None:
            radii = shape_first
            info = dict(info_first or info)
            dinfo = {**last_dinfo, "status": "ok_no_texture"}
            info["anchor_survived_retry"] = True
        else:
            radii, dinfo = (
                np.asarray(shape, float),
                {**last_dinfo, "status": "ok_no_texture"},
            )
    info["budget_tried"] = float(budget)
    form_fit_info: dict = {}
    if (
        bool(post_texture_form_fit)
        and str(anchor_mode) != "wall"
        and (radii is not None)
    ):
        from laguerre_core.free_domain._fine_delivery import cell_frame

        radii, form_fit_info = _post_texture_form_fit(
            np.asarray(radii, float),
            np.asarray(wall, float),
            float(volume),
            float(target_e),
            float(target_f),
            dirs,
            faces,
            cell_frame(np.asarray(rooms.hull(int(cell))[0], float)),
            rounds=int(form_fit_rounds),
            tol=float(form_fit_tol),
        )
    closure_key = str(closure)
    if closure_key not in ("isotropic", "wall_affine"):
        raise ValueError(
            f"build_in_cell_body: closure must be 'isotropic' or 'wall_affine', got {closure!r}"
        )
    closure_info: dict = {}
    if closure_key == "wall_affine":
        radii, closure_info = _close_wall_affine_or_fallback(
            rooms, cell, dirs, faces, np.asarray(radii, float), volume, anchor, film_mm
        )
    else:
        radii, _closure = close_volume_isotropic(
            np.asarray(radii, float), float(volume), dirs, faces
        )
    vol, area = fan_vol_area(dirs, faces, radii[:, None])
    v = float(vol[0])
    info = {
        **info,
        **dinfo,
        **form_fit_info,
        "texture_closure_mode": str(texture_closure_mode),
        "post_texture_form_fit": bool(post_texture_form_fit),
        "anisotropy_frac": float(lam_used),
        "volume": v,
        "volume_rel_error": v / float(volume) - 1.0,
        "sphericity": float(
            (36.0 * np.pi * v * v) ** (1.0 / 3.0) / max(float(area[0]), 1e-30)
        ),
        "dihedral_sharp_share": dihedral_sharp_share(radii, dirs, faces),
        "wall_violation_max": float(np.max(radii - wall * (1.0 + 1e-09))),
        "wall_contact_area_frac": _face_area_on_wall(radii, wall, dirs, faces),
        "seed": int(seed),
    }
    if closure_key == "wall_affine":
        info["closure_mode"] = "wall_affine"
        info["closure_fallback"] = bool(closure_info.get("fallback", True))
        info["closure_fallback_reason"] = str(closure_info.get("fallback_reason", ""))
        info["closure_candidate"] = dict(closure_info.get("candidate", {}))
    info["form_measured_e"], info["form_measured_f"] = _measure_form(radii, dirs, faces)
    info["carve_result"] = CarveResult(
        radii=radii[:, None].astype(np.float32),
        amplitude=np.asarray([float(dinfo.get("amplitude_negative", 0.0))], float),
        amplitude_max=np.asarray([float(spec.max_amplitude)], float),
        scale=np.asarray([1.0], float),
        sphericity=np.asarray([info["sphericity"]], float),
        volume=np.asarray([v], float),
        volume_error=np.asarray([info["volume_rel_error"]], float),
        fill=np.asarray([float(np.max(radii / np.maximum(shape, 1e-30)))], float),
        inside=np.asarray([True]),
        reached=np.asarray([True]),
        volume_limited=np.asarray([False]),
        groove=np.zeros((len(dirs), 1), float),
        mtd_over_r=np.asarray([float(info.get("mtd_over_r", 0.0))], float),
    )
    return (radii, anchor, info)
