from __future__ import annotations
import inspect
from dataclasses import replace
import numpy as np
from laguerre_core.free_domain._bilateral_texture import (
    BilateralBasis,
    BilateralTextureSpec,
    _one_sided_sharpen,
    bilateral_displace,
    vertex_volume_weights,
)
from laguerre_core.free_domain._carve import fan_vol_area
from laguerre_core.free_domain._morphometry import (
    convex_hull_deficit,
    dihedral_sharp_share,
)
from laguerre_core.free_domain._wall_envelope import (
    ANCHOR_DEFAULTS,
    _gain_lambda_cap,
    _max_feasible_lambda,
    cap_radial_arms,
    near_wall_share,
    room_logs,
)

__all__ = [
    "affine_polytope_radial",
    "cell_affine_basis",
    "cell_affine_polytope_body",
    "get_native_texture_mode",
    "mesh_radial",
    "reset_native_texture_mode",
    "set_native_texture_mode",
]
_NATIVE_TEXTURE_MODES = (
    "radial",
    "fold_aware_normal",
    "fold_aware_inward",
    "radial_inward",
)
_NATIVE_TEXTURE_MODE = "radial"
_NATIVE_TEXTURE_MODE_SOURCE = "default"


def set_native_texture_mode(
    mode: str | None = None, *, source: str = "default"
) -> None:
    global _NATIVE_TEXTURE_MODE, _NATIVE_TEXTURE_MODE_SOURCE
    m = "radial" if mode is None else str(mode)
    if m not in _NATIVE_TEXTURE_MODES:
        raise ValueError(
            f"native texture mode must be one of {_NATIVE_TEXTURE_MODES}, got {m!r}"
        )
    _NATIVE_TEXTURE_MODE = m
    _NATIVE_TEXTURE_MODE_SOURCE = str(source)


def get_native_texture_mode() -> tuple[str, str]:
    return (_NATIVE_TEXTURE_MODE, _NATIVE_TEXTURE_MODE_SOURCE)


def reset_native_texture_mode() -> None:
    set_native_texture_mode("radial", source="default")


def _native_bilateral_displace(
    shape: np.ndarray,
    wall: np.ndarray,
    volume: float,
    basis: BilateralBasis,
    *,
    seed: int,
    mtd_target: float | None,
):
    fn = bilateral_displace
    try:
        params = inspect.signature(fn).parameters
        supports_mode = "closure_mode" in params or any(
            (p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        )
    except (TypeError, ValueError):
        supports_mode = True
    kwargs = {"seed": int(seed), "mtd_target": mtd_target}
    if supports_mode:
        kwargs["closure_mode"] = "isotropic"
    return fn(shape, wall, volume, basis, **kwargs)


def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, float)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = np.zeros_like(v)
    for c in range(3):
        np.add.at(vn, f[:, c], fn)
    ln = np.linalg.norm(vn, axis=1)
    out = np.zeros_like(vn)
    good = ln > 1e-30
    out[good] = vn[good] / ln[good, None]
    return out


def _vertex_area_weights(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, float)
    f = np.asarray(faces, np.int64)
    tri = v[f]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    w = np.zeros(len(v), float)
    for c in range(3):
        np.add.at(w, f[:, c], area)
    return w


def _inverted_face_mask(
    base_verts: np.ndarray, verts: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    f = np.asarray(faces, np.int64)
    pb = np.asarray(base_verts, float)[f]
    pv = np.asarray(verts, float)[f]
    nb = np.cross(pb[:, 1] - pb[:, 0], pb[:, 2] - pb[:, 0])
    nv = np.cross(pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0])
    return np.einsum("ij,ij->i", nb, nv) < 0.0


def _folded_face_mask(
    verts: np.ndarray, faces: np.ndarray, anchor: np.ndarray
) -> np.ndarray:
    f = np.asarray(faces, np.int64)
    tri = np.asarray(verts, float)[f]
    nv = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return (
        np.einsum("ij,ij->i", nv, tri.mean(axis=1) - np.asarray(anchor, float)[None, :])
        <= 0.0
    )


def _fold_aware_normal_displace(
    base_verts: np.ndarray,
    faces: np.ndarray,
    wall: np.ndarray,
    volume: float,
    anchor: np.ndarray,
    rooms,
    cell: int,
    spec: BilateralTextureSpec,
    *,
    seed: int,
    mtd_target: float | None,
    film_mm: float,
    measured,
    target_e: float,
    target_f: float,
    err0: float,
    limit: float,
    inward_only: bool = False,
    max_iter: int = 24,
) -> tuple[np.ndarray, dict] | None:
    base = np.asarray(base_verts, float)
    f = np.asarray(faces, np.int64)
    vol_t = float(volume)
    n = len(base)
    if n < 4 or len(f) < 4 or (not np.isfinite(vol_t)) or (vol_t <= 0.0):
        return None
    anc = np.asarray(anchor, float)
    film = float(max(film_mm, 0.0))
    rr0 = np.linalg.norm(base - anc, axis=1)
    if not np.all(np.isfinite(rr0)) or float(rr0.min()) <= 0.0:
        return None

    def _no_texture(guard: str) -> tuple[np.ndarray, dict]:
        return (
            base.copy(),
            {
                "status": "no_texture",
                "amplitude_positive": 0.0,
                "amplitude_negative": 0.0,
                "folded_faces": 0,
                "inverted_faces": 0,
                "ef_guard": guard,
                "form_err": float(err0),
                "mtd_over_r": float(
                    convex_hull_deficit(rr0, (base - anc) / rr0[:, None], f)
                ),
                "wall_violation_max": 0.0,
                "texture_mode": "fold_aware_normal",
                "fold_aware_iterations": 0,
                "anchor_criterion_used": False,
            },
        )

    vn = _vertex_normals(base, f)
    if not np.all(np.isfinite(vn)) or float(np.min(np.linalg.norm(vn, axis=1))) <= 0.5:
        return _no_texture("rejected")
    aw = _vertex_area_weights(base, f)
    wsum = float(aw.sum())
    if wsum <= 0.0:
        return _no_texture("rejected")
    basis = BilateralBasis.build(vn, f, spec)
    h = np.asarray(basis.raw_field(int(seed)), float)
    h = h - float(np.sum(aw * h) / wsum)
    pos, neg = _one_sided_sharpen(h, spec.pit_exponent, spec.bump_exponent)
    if not pos.any() or not neg.any():
        return _no_texture("rejected")
    if inward_only:
        pos = np.zeros_like(pos)
    w_pos = float(np.sum(aw * pos))
    w_neg = float(np.sum(aw * neg))
    if not spec.preserve_volume:
        ratio = 1.0
    elif inward_only:
        ratio = 1.0
    elif w_pos <= 0.0 or w_neg >= 0.0:
        return _no_texture("rejected")
    else:
        ratio = w_pos / max(-w_neg, 1e-30)
    if not np.isfinite(ratio) or ratio <= 0.0:
        return _no_texture("rejected")
    r_eq = (3.0 * vol_t / (4.0 * np.pi)) ** (1.0 / 3.0)
    base_anchor_fold = _folded_face_count(base, f, anc)
    use_anchor = int(base_anchor_fold) == 0

    def _state(pts2: np.ndarray):
        rel = pts2 - anc
        r = np.linalg.norm(rel, axis=1)
        if not np.all(np.isfinite(r)) or float(r.min()) <= 1e-30:
            return None
        dd = rel / r[:, None]
        wall2 = np.asarray(rooms.radial(int(cell), dd, anc), float) - film
        return (r, dd, wall2)

    def _closure(pts2: np.ndarray):
        rel = pts2 - anc
        r = np.linalg.norm(rel, axis=1)
        dd = rel / r[:, None]
        for _k in range(6):
            vol, _a = fan_vol_area(dd, f, r[:, None])
            v = float(vol[0])
            if not np.isfinite(v) or v <= 0.0:
                return None
            s = (vol_t / v) ** (1.0 / 3.0)
            if abs(s - 1.0) <= 1e-12:
                break
            pts2 = anc + rel * s
            rel = pts2 - anc
            r = np.linalg.norm(rel, axis=1)
            dd = rel / r[:, None]
        return (pts2, r, dd)

    ladder = np.linspace(float(spec.max_amplitude), 0.0, 16)[:-1]
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    n_iter_total = 0
    for amp in ladder:
        amp = float(amp)
        if amp <= 0.0:
            continue
        d = (amp * r_eq * (pos + ratio * neg))[:, None] * vn
        pts2 = None
        for _it in range(max_iter):
            n_iter_total += 1
            cand = base + d
            st = _state(cand)
            if st is None:
                break
            r, dd, wall2 = st
            fm = _inverted_face_mask(base, cand, f)
            if use_anchor:
                fm = fm | _folded_face_mask(cand, f, anc)
            bad = np.zeros(n, bool)
            if fm.any():
                bad[np.unique(f[fm])] = True
            bad |= r > wall2 * (1.0 + 1e-09)
            if bad.any():
                d[bad] *= 0.5
                continue
            got = _closure(cand)
            if got is None:
                break
            pts2c, r2, dd2 = got
            st2 = _state(pts2c)
            if st2 is None:
                break
            r2, dd2, wall2 = st2
            fm2 = _inverted_face_mask(base, pts2c, f)
            if use_anchor:
                fm2 = fm2 | _folded_face_mask(pts2c, f, anc)
            bad2 = np.zeros(n, bool)
            if fm2.any():
                bad2[np.unique(f[fm2])] = True
            bad2 |= r2 > wall2 * (1.0 + 1e-09)
            if bad2.any():
                d = np.asarray(pts2c - base, float).copy()
                d[bad2] *= 0.5
                continue
            e, ft = measured(pts2c, f)
            err = abs(np.log(max(e, 1e-09) / target_e)) + abs(
                np.log(max(ft, 1e-09) / target_f)
            )
            if err > float(limit):
                break
            mtd = float(convex_hull_deficit(r2, dd2, f))
            if best is None or mtd > best[0]:
                best = (mtd, amp, pts2c, r2)
            pts2 = pts2c
            break
        if pts2 is None:
            continue
        if best is not None and best[1] >= amp:
            break
    if best is None:
        return _no_texture("rejected")
    mtd, amp, pts2, rr2 = best
    rel = pts2 - anc
    dd2 = rel / rr2[:, None]
    e_m, f_m = measured(pts2, f)
    err = abs(np.log(max(e_m, 1e-09) / target_e)) + abs(
        np.log(max(f_m, 1e-09) / target_f)
    )
    return (
        pts2,
        {
            "status": "ok",
            "amplitude_positive": float(amp if not inward_only else 0.0),
            "amplitude_negative": float(amp * (ratio if not inward_only else 1.0)),
            "folded_faces": 0,
            "inverted_faces": 0,
            "ef_guard": "pass",
            "form_err": float(err),
            "mtd_over_r": float(mtd),
            "wall_violation_max": 0.0,
            "texture_mode": "fold_aware_normal",
            "fold_aware_iterations": int(n_iter_total),
            "anchor_criterion_used": bool(use_anchor),
            "mtd_target": None if mtd_target is None else float(mtd_target),
        },
    )


def affine_polytope_radial(
    dirs: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    centroid: np.ndarray,
    rot: np.ndarray,
    log_axes: np.ndarray,
) -> np.ndarray:
    d = np.asarray(dirs, float)
    n = np.asarray(normals, float)
    b = np.asarray(offsets, float) - n @ np.asarray(centroid, float)
    r = np.asarray(rot, float)
    u_local = d @ r
    q = u_local * np.exp(-np.asarray(log_axes, float))[None, :]
    nm = np.linalg.norm(q, axis=1)
    u_hat = q / np.maximum(nm, 1e-300)[:, None] @ r.T
    dot = u_hat @ n.T
    ok = dot > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ok, b[None, :] / np.where(ok, dot, 1.0), np.inf)
    base = t.min(axis=1)
    out = base / np.maximum(nm, 1e-300)
    return np.where(np.isfinite(out), np.maximum(out, 0.0), 0.0)


def _logs_of(e_app: float, f_app: float) -> np.ndarray:
    le, lf = (np.log(max(float(e_app), 1e-06)), np.log(max(float(f_app), 1e-06)))
    return np.array([(2.0 * le + lf) / 3.0, (-le + lf) / 3.0, (-le - 2.0 * lf) / 3.0])


def _search_logs(
    score, logs_ref: np.ndarray, *, span: float = 0.7, grid: int = 5, rounds: int = 3
):
    ref = np.asarray(logs_ref, float)
    best = (float(score(ref)), ref.copy())
    for le in np.linspace(-span, span, grid):
        for lf in np.linspace(-span, span, grid):
            logs = _logs_of(float(np.exp(le)), float(np.exp(lf)))
            err = score(logs)
            if np.isfinite(err) and err < best[0]:
                best = (err, logs)
    step = span / 4.0
    for _ in range(int(rounds)):
        base_logs = np.asarray(best[1], float)
        improved = False
        for d0 in (-step, 0.0, step):
            for d1 in (-step, 0.0, step):
                logs = base_logs + np.array([d0, d1, -(d0 + d1)])
                err = score(logs)
                if np.isfinite(err) and err < best[0]:
                    best = (err, logs)
                    improved = True
        if not improved:
            break
        step *= 0.5
    return (np.asarray(best[1], float), float(best[0]))


def _resolve_lambda(
    feasible, logs_ref: np.ndarray, anisotropy_frac: float
) -> tuple[float, float] | None:
    if not feasible(0.0, logs_ref):
        return None
    lam_max = 0.0
    for lam in np.linspace(1.0, 0.0, 21):
        if feasible(float(lam), logs_ref):
            lam_max = float(lam)
            break
    lo, hi = (lam_max, min(1.0, lam_max + 0.05))
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if feasible(mid, logs_ref):
            lo, lam_max = (mid, mid)
        else:
            hi = mid
    lam_used = float(np.clip(anisotropy_frac, 0.0, 1.0)) * lam_max
    if not feasible(lam_used, logs_ref):
        lo2, hi2 = (0.0, lam_used)
        for _ in range(24):
            mid = 0.5 * (lo2 + hi2)
            if feasible(mid, logs_ref):
                lo2 = mid
            else:
                hi2 = mid
        lam_used = lo2
    return (float(lam_used), float(lam_max))


def cell_affine_basis(
    rooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    volume: float,
    target_e: float,
    target_f: float,
    *,
    anisotropy_frac: float = 0.8,
    form_mode: str = "fit",
    wall: np.ndarray | None = None,
    anchor: np.ndarray | None = None,
    logs_fixed: np.ndarray | None = None,
    anchor_mode: str = "off",
    anchor_reserve: float = ANCHOR_DEFAULTS["reserve"],
    anchor_gain_cap: float = ANCHOR_DEFAULTS["gain_cap"],
    anchor_contact_scale: float = ANCHOR_DEFAULTS["contact_scale"],
    anchor_grid: int = ANCHOR_DEFAULTS["grid"],
    arm_ratio: float = 0.0,
    arm_rounds: int = ANCHOR_DEFAULTS["arm_rounds"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, dict] | None:
    from scipy.spatial import ConvexHull
    from laguerre_core.free_domain._fine_delivery import cell_frame
    from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

    verts, _hfaces, normals, offsets = rooms.hull(int(cell))
    c = np.asarray(rooms.centroid[int(cell)] if anchor is None else anchor, float)
    rot = cell_frame(np.asarray(verts, float))
    wl = np.asarray(rooms.radial(int(cell), dirs, c) if wall is None else wall, float)
    e_t, f_t = (max(float(target_e), 1.0), max(float(target_f), 1.0))
    vol_t = float(volume)
    if vol_t <= 0.0 or float(wl.max(initial=0.0)) <= 0.0:
        return None
    if float(arm_ratio) > 0.0:
        wl = cap_radial_arms(wl, faces, float(arm_ratio), rounds=arm_rounds)
    anchored = str(anchor_mode) == "wall"
    gate = wl * (1.0 - float(np.clip(anchor_reserve, 0.0, 0.9))) if anchored else wl

    def build(logs: np.ndarray) -> np.ndarray | None:
        r0 = affine_polytope_radial(dirs, normals, offsets, c, rot, logs)
        if float(r0.max(initial=0.0)) <= 0.0:
            return None
        v = float(fan_vol_area(dirs, faces, r0[:, None])[0][0])
        if not np.isfinite(v) or v <= 0.0:
            return None
        r = r0 * (vol_t / v) ** (1.0 / 3.0)
        if not np.all(np.isfinite(r)) or float(r.min()) <= 0.0:
            return None
        return r

    def measured(r: np.ndarray) -> tuple[float, float]:
        e, f = compute_target_form_ratios(
            np.asarray(r, float)[:, None] * np.asarray(dirs, float), faces
        )
        return (float(e), float(f))

    def err_of(r: np.ndarray | None) -> float:
        if r is None:
            return float("inf")
        e, f = measured(r)
        return abs(np.log(max(e, 1e-09) / e_t)) + abs(np.log(max(f, 1e-09) / f_t))

    logs_ref = np.asarray(
        _logs_of(e_t, f_t) if logs_fixed is None else logs_fixed, float
    )
    fit_info: dict = {"form_mode": str(form_mode)}

    def feasible(lam: float, logs: np.ndarray) -> np.ndarray | None:
        r = build(float(lam) * np.asarray(logs, float))
        if r is None or np.any(r > gate * (1.0 + 1e-09)):
            return None
        return r

    logs_use = logs_ref
    lam_used = 0.0
    lam_max = 0.0
    anchor_done = False
    if logs_fixed is None and anchored:
        _v_room = float(fan_vol_area(dirs, faces, wl[:, None])[0][0])
        _s0 = (vol_t / _v_room) ** (1.0 / 3.0) if _v_room > 0.0 else 0.0
        if not np.isfinite(_s0) or _s0 <= 0.0 or _s0 >= 1.0:
            anchored = False
        else:
            gscale = 1.0
            if logs_fixed is not None:
                logs_wall = np.asarray(logs_fixed, float)
                logs_wall = logs_wall - float(logs_wall.mean())
            else:
                logs_wall = room_logs(dirs, rot, wl, s0=_s0)
                for _ in range(2):
                    _lam_probe = _max_feasible_lambda(
                        feasible, logs_wall * gscale, iters=10
                    )
                    if _lam_probe is None:
                        break
                    _r_probe = feasible(_lam_probe, logs_wall * gscale)
                    _rho = float(np.max(_r_probe / wl)) if _r_probe is not None else 0.0
                    if _rho >= 1.0 - float(anchor_reserve) - 1e-09:
                        break
                    if _rho <= 0.001:
                        break
                    gscale *= min(1.0 / _rho, 3.0)
                logs_wall = logs_wall * gscale
            strength = float(np.clip(float(anisotropy_frac), 0.0, 1.0))
            fit_info.update(
                {
                    "anchor_mode": "wall",
                    "anchor_strength": strength,
                    "anchor_reserve": float(anchor_reserve),
                    "anchor_gain_cap": float(anchor_gain_cap),
                    "arm_ratio": float(arm_ratio),
                }
            )
            best_anchor: tuple[float, np.ndarray, float, np.ndarray, float] | None = (
                None
            )
            _blend = (
                [1.0]
                if logs_fixed is not None
                else list(np.linspace(0.0, 1.0, max(int(anchor_grid), 2)))
            )
            for _a in _blend:
                L = (1.0 - float(_a)) * logs_wall + float(_a) * logs_ref
                L = L - float(L.mean())
                _lam = _max_feasible_lambda(feasible, L, iters=10)
                if _lam is None:
                    continue
                _lam = (
                    min(float(_lam), _gain_lambda_cap(L, float(anchor_gain_cap)))
                    * strength
                )
                if _lam <= 0.0:
                    continue
                r = feasible(_lam, L)
                if r is None:
                    continue
                _share = near_wall_share(
                    r, wl, dirs, faces, scale=float(anchor_contact_scale)
                )
                _form = err_of(r)
                if (
                    best_anchor is None
                    or _share > best_anchor[0] + 1e-06
                    or (
                        abs(_share - best_anchor[0]) <= 1e-06 and _form < best_anchor[4]
                    )
                ):
                    best_anchor = (_share, L, float(_lam), r, _form)
            if best_anchor is not None:
                share_a, logs_use, lam_used, r_use_a, _form_a = best_anchor
                _compose = feasible(lam_used, logs_ref)
                fit_info.update(
                    {
                        "anchor_lam": float(lam_used),
                        "anchor_share": float(share_a),
                        "anchor_logs": [float(x) for x in logs_use],
                        "anchor_gain_scale": float(gscale),
                        "anchor_axes": [float(x) for x in np.exp(lam_used * logs_use)],
                        "form_err_fit": float(_form_a),
                        "form_err_compose": float(err_of(_compose))
                        if _compose is not None
                        else float("inf"),
                    }
                )
            else:
                anchored = False
            anchor_done = bool(fit_info.get("anchor_lam") is not None)
    if not anchor_done:
        _lambda = _resolve_lambda(
            lambda lam, logs: feasible(lam, logs) is not None, logs_ref, anisotropy_frac
        )
        if _lambda is None and anchored:
            gate = wl
            _lambda = _resolve_lambda(
                lambda lam, logs: feasible(lam, logs) is not None,
                logs_ref,
                anisotropy_frac,
            )
            if _lambda is not None:
                fit_info["anchor_reserve_relaxed"] = True
        if _lambda is None:
            return None
        lam_used, lam_max = _lambda

        def score(logs: np.ndarray) -> float:
            r = feasible(lam_used, logs)
            if r is None:
                return float("inf")
            return err_of(r)

        if logs_fixed is None and str(form_mode) in ("fit", "wall"):
            logs_use, _form_err = _search_logs(score, logs_ref)
            fit_info["form_err_fit"] = float(_form_err)
    r_use = feasible(lam_used, logs_use)
    if r_use is None:
        r_use = feasible(lam_used, logs_ref)
        logs_use = logs_ref
    if r_use is None:
        return None
    lam_hi = float(lam_used)
    v0 = float(fan_vol_area(dirs, faces, r_use[:, None])[0][0])
    hull_verts = (np.asarray(verts, float) - c) @ rot * np.exp(lam_hi * logs_use)[
        None, :
    ] @ rot.T + c
    e_del, f_del = measured(r_use)
    fit_info.update(
        {
            "anisotropy_frac": float(lam_hi),
            "anisotropy_max": float(lam_max),
            "fit_logs": [float(x) for x in logs_use],
            "log_axes": [float(x) for x in np.exp(lam_hi * logs_use)],
            "base_volume_rel_error": v0 / vol_t - 1.0,
            "form_measured_e": e_del,
            "form_measured_f": f_del,
            "cell_convex_volume": float(ConvexHull(np.asarray(verts, float)).volume),
        }
    )
    return (np.asarray(r_use, float), c, hull_verts, float(lam_hi), fit_info)


def _outward_faces(
    verts: np.ndarray, faces: np.ndarray, normals: np.ndarray
) -> np.ndarray:
    f = np.asarray(faces, np.int64).copy()
    vv = np.asarray(verts, float)
    nrm = np.asarray(normals, float)
    a, b, c = (vv[f[:, 0]], vv[f[:, 1]], vv[f[:, 2]])
    flip = np.einsum("ij,ij->i", nrm, np.cross(b - a, c - a)) < 0.0
    f[flip] = f[flip][:, [0, 2, 1]]
    return f


def _folded_face_count(verts: np.ndarray, faces: np.ndarray, anchor: np.ndarray) -> int:
    tri = np.asarray(verts, float)[np.asarray(faces, np.int64)]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    rel = tri.mean(axis=1) - np.asarray(anchor, float)[None, :]
    return int((np.einsum("ij,ij->i", nrm, rel) <= 0.0).sum())


def _inverted_face_count(
    base_verts: np.ndarray, verts: np.ndarray, faces: np.ndarray
) -> int:
    f = np.asarray(faces, np.int64)
    pb = np.asarray(base_verts, float)[f]
    pv = np.asarray(verts, float)[f]
    nb = np.cross(pb[:, 1] - pb[:, 0], pb[:, 2] - pb[:, 0])
    nv = np.cross(pv[:, 1] - pv[:, 0], pv[:, 2] - pv[:, 0])
    return int((np.einsum("ij,ij->i", nb, nv) < 0.0).sum())


def _clean_native_mesh(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    v_in = np.asarray(verts, float)
    f_in = np.asarray(faces, np.int64)
    if v_in.ndim != 2 or v_in.shape[1] != 3 or f_in.ndim != 2 or (f_in.shape[1] != 3):
        return None
    if len(v_in) < 4 or len(f_in) < 4:
        return None
    if not np.isfinite(v_in).all():
        return None

    def _closed(f: np.ndarray) -> bool:
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        _ue, cnt = np.unique(e, axis=0, return_counts=True)
        if np.any(cnt != 2):
            return False
        de = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        _ud, dcnt = np.unique(de, axis=0, return_counts=True)
        return not np.any(dcnt != 1)

    area2 = np.linalg.norm(
        np.cross(
            v_in[f_in[:, 1]] - v_in[f_in[:, 0]], v_in[f_in[:, 2]] - v_in[f_in[:, 0]]
        ),
        axis=1,
    )
    fs = np.sort(f_in, axis=1)
    _uf, fcnt = np.unique(fs, axis=0, return_counts=True)
    _uv, vcnt = np.unique(np.round(v_in, 12), axis=0, return_counts=True)
    clean_already = (
        bool(np.all(fcnt == 1))
        and bool(np.all(vcnt == 1))
        and bool(np.all(area2 > 0.0))
        and bool(np.all(f_in[:, 0] != f_in[:, 1]))
        and bool(np.all(f_in[:, 1] != f_in[:, 2]))
        and bool(np.all(f_in[:, 0] != f_in[:, 2]))
        and _closed(f_in)
    )
    if clean_already:
        return (v_in, f_in)
    key = np.round(v_in, 12)
    _uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    if len(first) < len(v_in):
        order = np.argsort(first)
        remap = np.empty(len(first), np.int64)
        remap[order] = np.arange(len(first))
        v = v_in[first[order]]
        f = remap[inv][f_in]
    else:
        v, f = (v_in, f_in)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f) == 0:
        return None
    tri = v[f]
    area2 = np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    f = f[area2 > 0.0]
    if len(f) == 0:
        return None
    _fs, first_f = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    f = f[np.sort(first_f)]
    if not _closed(f):
        return None
    used = np.unique(f)
    if len(used) < len(v):
        remap = -np.ones(len(v), np.int64)
        remap[used] = np.arange(len(used))
        v = v[used]
        f = remap[f]
    return (v, f)


def mesh_radial(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(verts, float)
    o = v.mean(axis=0)
    rel = v - o
    rr = np.linalg.norm(rel, axis=1)
    f = np.asarray(faces, np.int64)
    if rr.size == 0 or float(rr.min()) <= 1e-30:
        return (np.zeros(len(v)), np.zeros_like(v), f)
    return (rr, rel / rr[:, None], f)


def _radial_inward_displace(
    base_verts: np.ndarray,
    faces: np.ndarray,
    volume: float,
    anchor: np.ndarray,
    rooms,
    cell: int,
    spec: BilateralTextureSpec,
    *,
    seed: int,
    film_mm: float,
    measured,
    target_e: float,
    target_f: float,
    err0: float,
    limit: float,
    max_iter: int = 24,
) -> tuple[np.ndarray, dict] | None:
    base = np.asarray(base_verts, float)
    f = np.asarray(faces, np.int64)
    vol_t = float(volume)
    anc = np.asarray(anchor, float)
    n = len(base)
    if n < 4 or len(f) < 4 or (not np.isfinite(vol_t)) or (vol_t <= 0.0):
        return None
    film = float(max(film_mm, 0.0))
    rel0 = base - anc
    rr0 = np.linalg.norm(rel0, axis=1)
    if not np.all(np.isfinite(rr0)) or float(rr0.min()) <= 0.0:
        return None
    dd0 = rel0 / rr0[:, None]

    def _no_texture(guard: str) -> tuple[np.ndarray, dict]:
        return (
            base.copy(),
            {
                "status": "no_texture",
                "amplitude_positive": 0.0,
                "amplitude_negative": 0.0,
                "folded_faces": 0,
                "inverted_faces": 0,
                "ef_guard": guard,
                "form_err": float(err0),
                "mtd_over_r": float(convex_hull_deficit(rr0, dd0, f)),
                "wall_violation_max": 0.0,
                "texture_mode": "radial_inward",
                "fold_aware_iterations": 0,
            },
        )

    basis = BilateralBasis.build(dd0, f, spec)
    h = np.asarray(basis.raw_field(int(seed)), float)
    w = vertex_volume_weights(dd0, f, rr0)
    wsum = float(w.sum())
    if wsum > 0.0:
        h = h - float(np.sum(w * h) / wsum)
    _pos, neg = _one_sided_sharpen(h, spec.pit_exponent, spec.bump_exponent)
    if not neg.any():
        return _no_texture("rejected")
    base_anchor_fold = _folded_face_count(base, f, anc)
    use_anchor = int(base_anchor_fold) == 0
    ladder = np.linspace(float(spec.max_amplitude), 0.0, 16)[:-1]
    best: tuple[float, float, np.ndarray] | None = None
    n_iter_total = 0
    for amp in ladder:
        amp = float(amp)
        if amp <= 0.0:
            continue
        delta = (rr0 * amp * neg)[:, None] * dd0
        pts_ok = None
        for _it in range(max_iter):
            n_iter_total += 1
            cand = base + delta
            rel = cand - anc
            r = np.linalg.norm(rel, axis=1)
            if not np.all(np.isfinite(r)) or float(r.min()) <= 1e-30:
                break
            dd = rel / r[:, None]
            wall2 = np.asarray(rooms.radial(int(cell), dd, anc), float) - film
            fm = _inverted_face_mask(base, cand, f)
            if use_anchor:
                fm = fm | _folded_face_mask(cand, f, anc)
            bad = np.zeros(n, bool)
            if fm.any():
                bad[np.unique(f[fm])] = True
            bad |= r > wall2 * (1.0 + 1e-09)
            if bad.any():
                delta[bad] *= 0.5
                continue
            for _k in range(6):
                vol, _a = fan_vol_area(dd, f, r[:, None])
                v = float(vol[0])
                if not np.isfinite(v) or v <= 0.0:
                    break
                s = (vol_t / v) ** (1.0 / 3.0)
                cand = anc + (cand - anc) * s
                rel = cand - anc
                r = np.linalg.norm(rel, axis=1)
                dd = rel / r[:, None]
                if abs(s - 1.0) <= 1e-12:
                    break
            wall2 = np.asarray(rooms.radial(int(cell), dd, anc), float) - film
            fm = _inverted_face_mask(base, cand, f)
            if use_anchor:
                fm = fm | _folded_face_mask(cand, f, anc)
            bad = np.zeros(n, bool)
            if fm.any():
                bad[np.unique(f[fm])] = True
            bad |= r > wall2 * (1.0 + 1e-09)
            if bad.any():
                delta = np.asarray(cand - base, float).copy()
                delta[bad] *= 0.5
                continue
            e, ft = measured(cand, f)
            err = abs(np.log(max(e, 1e-09) / target_e)) + abs(
                np.log(max(ft, 1e-09) / target_f)
            )
            if err > float(limit):
                break
            mtd = float(convex_hull_deficit(r, dd, f))
            if best is None or mtd > best[0]:
                best = (mtd, amp, cand)
            pts_ok = cand
            break
        if pts_ok is not None:
            break
    if best is None:
        return _no_texture("rejected")
    mtd, amp, cand = best
    e_m, f_m = measured(cand, f)
    err = abs(np.log(max(e_m, 1e-09) / target_e)) + abs(
        np.log(max(f_m, 1e-09) / target_f)
    )
    return (
        cand,
        {
            "status": "ok",
            "amplitude_positive": 0.0,
            "amplitude_negative": float(amp),
            "folded_faces": 0,
            "inverted_faces": 0,
            "ef_guard": "pass",
            "form_err": float(err),
            "mtd_over_r": float(mtd),
            "wall_violation_max": 0.0,
            "texture_mode": "radial_inward",
            "fold_aware_iterations": int(n_iter_total),
            "anchor_criterion_used": bool(use_anchor),
        },
    )


def cell_affine_polytope_body(
    rooms,
    cell: int,
    volume: float,
    target_e: float,
    target_f: float,
    spec: BilateralTextureSpec | None = None,
    *,
    seed: int,
    film_mm: float = 0.0,
    mtd_target: float | None = None,
    anisotropy_frac: float = 0.8,
    form_mode: str = "fit",
    headroom_search: bool = True,
    texture_mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict] | None:
    from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
    from laguerre_core.free_domain._fine_delivery import (
        cell_frame,
        facet_parallel_area_fraction,
    )
    from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

    spec = BilateralTextureSpec() if spec is None else spec
    spec.validate()
    _mode = str(get_native_texture_mode()[0] if texture_mode is None else texture_mode)
    if _mode not in _NATIVE_TEXTURE_MODES:
        raise ValueError(
            f"native texture mode must be one of {_NATIVE_TEXTURE_MODES}, got {_mode!r}"
        )
    verts, _hf_raw, normals, offsets = rooms.hull(int(cell))
    verts = np.asarray(verts, float)
    n_abs = np.asarray(normals, float)
    off_abs = np.asarray(offsets, float)
    c = np.asarray(rooms.centroid[int(cell)], float)
    rot = cell_frame(verts)
    b_abs = off_abs - n_abs @ c
    e_t, f_t = (max(float(target_e), 1.0), max(float(target_f), 1.0))
    vol_t = float(volume)
    if vol_t <= 0.0:
        return None
    hs_cell = np.hstack([n_abs, -off_abs[:, None]])

    def build(logs: np.ndarray):
        m_inv = rot @ np.diag(np.exp(-np.asarray(logs, float))) @ rot.T
        n_m = n_abs @ m_inv
        off_m = b_abs + n_m @ c
        hs = np.vstack([hs_cell, np.hstack([n_m, -off_m[:, None]])])
        try:
            inter = np.asarray(HalfspaceIntersection(hs, c).intersections, float)
        except (QhullError, ValueError):
            return None
        if len(inter) < 4:
            return None
        vv = np.unique(np.round(inter, 12), axis=0)
        if len(vv) < 4:
            return None
        try:
            hull = ConvexHull(vv)
        except QhullError:
            return None
        vol0 = float(hull.volume)
        if not np.isfinite(vol0) or vol0 <= 0.0:
            return None
        scale = (vol_t / vol0) ** (1.0 / 3.0)
        if scale > 1.0 + 1e-09:
            return None
        pts = c + (vv - c) * scale
        rel = pts - c
        rr = np.linalg.norm(rel, axis=1)
        if not np.all(np.isfinite(rr)) or float(rr.min()) <= 0.0:
            return None
        dd = rel / rr[:, None]
        wall = np.asarray(rooms.radial(int(cell), dd, c), float) - float(
            max(film_mm, 0.0)
        )
        if np.any(rr > wall * (1.0 + 1e-09)):
            return None
        return (
            pts,
            dd,
            rr,
            wall,
            _outward_faces(pts, hull.simplices, hull.equations[:, :3]),
        )

    def measured(mesh_pts: np.ndarray, mesh_faces: np.ndarray) -> tuple[float, float]:
        e, f = compute_target_form_ratios(
            np.asarray(mesh_pts, float), np.asarray(mesh_faces, np.int64)
        )
        return (float(e), float(f))

    logs_ref = _logs_of(e_t, f_t)
    info: dict = {
        "form_mode": str(form_mode),
        "boundary": "native_polytope_clipped",
        "native_texture_mode": _mode,
    }

    def feasible(lam: float, logs: np.ndarray):
        return build(float(lam) * np.asarray(logs, float))

    resolved = _resolve_lambda(
        lambda lam, logs: feasible(lam, logs) is not None, logs_ref, anisotropy_frac
    )
    if resolved is None:
        return None
    _lam_budget, lam_max = resolved
    lam_used = _lam_budget
    logs_use = logs_ref
    _base_err_full = None

    def _probe_texture(budget: float):
        got = feasible(budget, logs_ref)
        if got is None:
            return None
        _pts, _dd, _rr, _wall, _mf = got
        _e, _f = measured(_pts, _mf)
        err = abs(np.log(max(_e, 1e-09) / e_t)) + abs(np.log(max(_f, 1e-09) / f_t))
        _rr2, _di = _native_bilateral_displace(
            np.asarray(_rr, float),
            _wall,
            vol_t,
            BilateralBasis.build(_dd, _mf, spec),
            seed=int(seed),
            mtd_target=mtd_target,
        )
        _rr2 = np.asarray(_rr2, float)
        _pts2 = c + _rr2[:, None] * _dd
        _nflip = _folded_face_count(_pts2, _mf, c)
        _ninv = _inverted_face_count(_pts, _pts2, _mf)
        _di = {**_di, "folded_faces": int(_nflip), "inverted_faces": int(_ninv)}
        return {
            "budget": float(budget),
            "err": float(err),
            "mtd": float(_di.get("mtd_over_r", 0.0)),
            "di": _di,
            "folded": int(_nflip),
            "inverted": int(_ninv),
        }

    _target_hit = (
        0.5 * float(mtd_target)
        if mtd_target is not None and float(mtd_target) > 0
        else 0.0
    )
    _best_probe = _probe_texture(lam_used)
    _base_err_full = None if _best_probe is None else _best_probe["err"]
    if (
        headroom_search
        and _best_probe is not None
        and (_target_hit > 0.0)
        and (_best_probe["mtd"] < _target_hit)
    ):
        _err_cap = max(_base_err_full, 0.0) + max(0.25 * max(_base_err_full, 0.0), 0.03)
        for _b in (0.75, 0.6, 0.45, 0.3, 0.15, 0.0):
            _cand_budget = float(_b) * lam_max
            if _cand_budget >= lam_used - 1e-12:
                continue
            _p = _probe_texture(_cand_budget)
            if _p is None:
                break
            if _p["err"] > _err_cap:
                break
            _p_ok = not _p["folded"] and (not _p["inverted"])
            if _p["mtd"] > _best_probe["mtd"] and _p_ok:
                _best_probe = _p
            if _p["mtd"] >= _target_hit and _p_ok:
                break
        if (
            _best_probe is not None
            and _best_probe["budget"] < lam_used - 1e-12
            and (not _best_probe["folded"])
            and (not _best_probe["inverted"])
        ):
            lam_used = float(_best_probe["budget"])
            info["headroom_budget"] = lam_used / max(lam_max, 1e-12)
            info["headroom_mtd_hit"] = float(_best_probe["mtd"]) / max(
                1e-09, 0.0 if mtd_target is None else float(mtd_target)
            )
            info["headroom_form_err"] = float(_best_probe["err"])
            info["headroom_form_err_delta"] = float(_best_probe["err"]) - float(
                _base_err_full or 0.0
            )

    def score(logs: np.ndarray) -> float:
        got = feasible(lam_used, logs)
        if got is None:
            return float("inf")
        e, f = measured(got[0], got[4])
        return abs(np.log(max(e, 1e-09) / e_t)) + abs(np.log(max(f, 1e-09) / f_t))

    if str(form_mode) == "fit":
        logs_use, _form_err = _search_logs(score, logs_ref)
        info["form_err_fit"] = float(_form_err)
    got = feasible(lam_used, logs_use)
    if got is None:
        got = feasible(lam_used, logs_ref)
        logs_use = logs_ref
    if got is None:
        return None
    pts, dd, rr, wall, mfaces = got
    e0, f0 = measured(pts, mfaces)
    err0 = abs(np.log(max(e0, 1e-09) / e_t)) + abs(np.log(max(f0, 1e-09) / f_t))
    _limit = max(1.2 * err0, 0.02)
    base_pts = c + np.asarray(rr, float)[:, None] * dd
    if _mode in ("fold_aware_normal", "fold_aware_inward", "radial_inward"):
        if _mode == "radial_inward":
            _fa = _radial_inward_displace(
                pts,
                mfaces,
                vol_t,
                c,
                rooms,
                int(cell),
                spec,
                seed=int(seed),
                film_mm=film_mm,
                measured=measured,
                target_e=e_t,
                target_f=f_t,
                err0=err0,
                limit=_limit,
            )
        else:
            _fa = _fold_aware_normal_displace(
                pts,
                mfaces,
                wall,
                vol_t,
                c,
                rooms,
                int(cell),
                spec,
                seed=int(seed),
                mtd_target=mtd_target,
                film_mm=film_mm,
                measured=measured,
                target_e=e_t,
                target_f=f_t,
                err0=err0,
                limit=_limit,
                inward_only=_mode == "fold_aware_inward",
            )
        if _fa is None:
            return None
        pts2, dinfo = _fa
        rel = np.asarray(pts2, float) - c
        rr2 = np.linalg.norm(rel, axis=1)
        if not np.all(np.isfinite(rr2)) or float(rr2.min()) <= 0.0:
            return None
        dd = rel / rr2[:, None]
        wall = np.asarray(rooms.radial(int(cell), dd, c), float) - float(
            max(film_mm, 0.0)
        )
    else:
        rr2, dinfo = (
            np.asarray(rr, float),
            {
                "status": "no_texture",
                "amplitude_negative": 0.0,
                "folded_faces": 0,
                "inverted_faces": 0,
            },
        )
        _best_bad: tuple[float, np.ndarray, dict] | None = None
        for _cap in (
            float(spec.positive_cap),
            float(spec.positive_cap) / 3.0,
            float(spec.positive_cap) / 9.0,
        ):
            _sp = replace(spec, positive_cap=_cap)
            _rr, _di = _native_bilateral_displace(
                np.asarray(rr, float),
                wall,
                vol_t,
                BilateralBasis.build(dd, mfaces, _sp),
                seed=int(seed),
                mtd_target=mtd_target,
            )
            _rr = np.asarray(_rr, float)
            _pts2 = c + _rr[:, None] * dd
            _e, _f = measured(_pts2, mfaces)
            _err = abs(np.log(max(_e, 1e-09) / e_t)) + abs(np.log(max(_f, 1e-09) / f_t))
            _nflip = _folded_face_count(_pts2, mfaces, c)
            _ninv = _inverted_face_count(base_pts, _pts2, mfaces)
            _di = {**_di, "folded_faces": int(_nflip), "inverted_faces": int(_ninv)}
            if _nflip or _ninv:
                continue
            if _best_bad is None or _err < _best_bad[0]:
                _best_bad = (_err, _rr, _di)
            if _err <= _limit:
                rr2, dinfo = (_rr, {**_di, "ef_guard": "pass", "form_err": float(_err)})
                break
        else:
            if _best_bad is not None and _best_bad[0] < err0:
                rr2, dinfo = (
                    _best_bad[1],
                    {
                        **_best_bad[2],
                        "ef_guard": "best_effort",
                        "form_err": float(_best_bad[0]),
                    },
                )
            else:
                dinfo = {
                    "status": "no_texture",
                    "amplitude_negative": 0.0,
                    "folded_faces": 0,
                    "inverted_faces": 0,
                    "ef_guard": "rejected",
                }
    rr2 = np.asarray(rr2, float)
    pts2 = c + rr2[:, None] * dd
    _n_vertices_before = len(pts2)
    cleaned = _clean_native_mesh(pts2, mfaces)
    if cleaned is None:
        return None
    _mesh_cleaned = bool(cleaned[0] is not pts2 or cleaned[1] is not mfaces)
    if _mesh_cleaned:
        pts2, mfaces = (np.asarray(cleaned[0], float), np.asarray(cleaned[1], np.int64))
        rel = pts2 - c
        rr2 = np.linalg.norm(rel, axis=1)
        if not np.all(np.isfinite(rr2)) or float(rr2.min()) <= 0.0:
            return None
        dd = rel / rr2[:, None]
    vol, area = fan_vol_area(dd, mfaces, rr2[:, None])
    v = float(vol[0])
    if not np.isfinite(v) or v <= 0.0 or abs(v / vol_t - 1.0) > 1e-09:
        return None
    r_eq = (3.0 * v / (4.0 * np.pi)) ** (1.0 / 3.0)
    info.update(
        {
            **dinfo,
            "anisotropy_frac": float(lam_used),
            "anisotropy_max": float(lam_max),
            "log_axes": [float(x) for x in np.exp(lam_used * logs_use)],
            "n_vertices": int(len(rr2)),
            "n_faces": int(len(mfaces)),
            "native_cleaned": _mesh_cleaned,
            "native_vertices_removed": int(_n_vertices_before - len(rr2)),
            "volume": v,
            "volume_rel_error": v / vol_t - 1.0,
            "sphericity": float(
                (36.0 * np.pi * v * v) ** (1.0 / 3.0) / max(float(area[0]), 1e-30)
            ),
            "mtd_over_r": convex_hull_deficit(rr2, dd, mfaces),
            "dihedral_sharp_share": dihedral_sharp_share(rr2, dd, mfaces),
            "wall_contact_area_frac": facet_parallel_area_fraction(
                rr2, dd, mfaces, n_abs, off_abs, c, r_eq
            ),
            "wall_violation_max": float(np.max(rr2 - wall * (1.0 + 1e-09))),
            "seed": int(seed),
        }
    )
    e_m, f_m = measured(pts2, mfaces)
    info["form_measured_e"], info["form_measured_f"] = (float(e_m), float(f_m))
    return (pts2, mfaces, c, info)


def _measure_form(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> tuple[float, float]:
    from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

    e, f = compute_target_form_ratios(
        np.asarray(radii, float)[:, None] * np.asarray(dirs, float), faces
    )
    return (float(e), float(f))
