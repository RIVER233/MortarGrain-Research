from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._carve import fan_vol_area
from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

__all__ = [
    "close_within_wall_newton",
    "close_volume_isotropic",
    "close_volume_wall_affine",
]
CONTACT_ANGLE_DEG = 5.0
CONTACT_DIST_REL = 0.005
DIR_CONTACT_SCALE = 0.97
CONTAINMENT_TOL = 1e-12
_CHUNK = 16


def close_within_wall_newton(
    trial: np.ndarray,
    wall: np.ndarray,
    volume: float,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    max_iter: int = 40,
    tol: float = 3e-13,
) -> tuple[np.ndarray | None, dict]:
    t = np.asarray(trial, float)
    one = t.ndim == 1
    if one:
        t = t[:, None]
    w = np.asarray(wall, float).reshape(-1)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    info: dict = {
        "status": "invalid",
        "ok": np.zeros(t.shape[1], dtype=bool)
        if t.ndim == 2
        else np.zeros(0, dtype=bool),
        "iterations": 0,
        "volume_rel_error": np.full(t.shape[1], np.nan) if t.ndim == 2 else np.zeros(0),
    }
    if t.ndim != 2 or len(w) != t.shape[0] or d.ndim != 2 or (d.shape[1] != 3):
        return (None, info)
    if t.shape[0] == 0 or t.shape[1] == 0 or f.ndim != 2 or (f.shape[1] != 3):
        return (None, info)
    if (
        not np.isfinite(volume)
        or float(volume) <= 0.0
        or (not np.isfinite(t).all())
        or (t <= 0.0).any()
    ):
        return (None, info)
    if not np.isfinite(w).all() or (w <= 0.0).any():
        info["status"] = "wall_invalid"
        return (None, info)
    tri = f
    det = (
        np.abs(
            np.einsum("ij,ij->i", d[tri[:, 0]], np.cross(d[tri[:, 1]], d[tri[:, 2]]))
        )
        / 6.0
    )

    def volumes(r: np.ndarray) -> np.ndarray:
        return np.sum(det[:, None] * r[tri[:, 0]] * r[tri[:, 1]] * r[tri[:, 2]], axis=0)

    raw_v = volumes(t)
    valid = np.isfinite(raw_v) & (raw_v > 0.0)
    cap_v = float(volumes(w[:, None])[0])
    if not np.isfinite(cap_v) or cap_v < float(volume) * (1.0 - float(tol)):
        info.update({"status": "capacity_short", "capacity": cap_v})
        return (None, info)
    out = np.full_like(t, np.nan)
    exact = np.full(t.shape[1], np.nan)
    exact[valid] = (float(volume) / raw_v[valid]) ** (1.0 / 3.0)
    exact_r = t * exact[None, :]
    active = valid & np.any(exact_r > w[:, None], axis=0)
    direct = valid & ~active
    out[:, direct] = exact_r[:, direct]
    if active.any():
        a = t[:, active]
        upper = np.max(w[:, None] / a, axis=0)
        lower = np.minimum(exact[active], upper)
        lower = np.where(exact[active] < upper, lower, 0.0)
        s = np.minimum(np.maximum(lower, 0.0), upper)
        converged = np.zeros_like(s, dtype=bool)
        n_iter = 0
        for _it in range(max(int(max_iter), 1)):
            n_iter = _it + 1
            raw = a * s[None, :]
            clipped = np.minimum(raw, w[:, None])
            products = (
                det[:, None]
                * clipped[tri[:, 0]]
                * clipped[tri[:, 1]]
                * clipped[tri[:, 2]]
            )
            v_now = products.sum(axis=0)
            error = v_now - float(volume)
            converged = np.abs(error) / float(volume) <= float(tol)
            if converged.all():
                break
            free = raw < w[:, None]
            degree = free[tri[:, 0]].astype(int) + free[tri[:, 1]] + free[tri[:, 2]]
            derivative = products * degree
            derivative = derivative.sum(axis=0) / np.maximum(s, 1e-300)
            lower = np.where(error < 0.0, s, lower)
            upper = np.where(error >= 0.0, s, upper)
            newton = s - error / np.maximum(derivative, 1e-300)
            inside = (newton > lower) & (newton < upper) & np.isfinite(newton)
            proposed = np.where(inside, newton, 0.5 * (lower + upper))
            s = np.where(converged, s, proposed)
        info["iterations"] = int(n_iter)
        raw = a * s[None, :]
        clipped = np.minimum(raw, w[:, None])
        v_final = volumes(clipped)
        good = (
            converged
            & np.isfinite(v_final)
            & (np.abs(v_final / float(volume) - 1.0) <= float(tol))
        )
        out[:, np.flatnonzero(active)[good]] = clipped[:, good]
        valid_idx = np.flatnonzero(active)
        valid[valid_idx[~good]] = False
    ok = valid & np.isfinite(out).all(axis=0)
    if not ok.any():
        info.update({"status": "not_converged", "ok": ok})
        return (None, info)
    out[:, ok] = np.minimum(out[:, ok], w[:, None])
    v_out = volumes(out[:, ok])
    rel = np.full(t.shape[1], np.nan)
    rel[ok] = v_out / float(volume) - 1.0
    info.update(
        {
            "status": "ok",
            "ok": ok,
            "volume_rel_error": rel,
            "active": active,
            "scale": np.divide(
                np.nanmean(out, axis=0),
                np.maximum(np.nanmean(t, axis=0), 1e-30),
                where=ok,
                out=np.full(t.shape[1], np.nan),
            ),
        }
    )
    result = out[:, 0] if one else out
    return (result, info)


def close_volume_isotropic(
    radii: np.ndarray, volume: float, dirs: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, dict]:
    r = np.asarray(radii, float)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    vol_t = float(volume)
    vol, _area = fan_vol_area(d, f, r[:, None])
    v = float(vol[0])
    info: dict = {
        "status": "invalid",
        "scale": 1.0,
        "volume": v,
        "volume_rel_error": float("nan"),
    }
    if not np.isfinite(vol_t) or vol_t <= 0.0 or (not np.isfinite(v)) or (v <= 0.0):
        return (r, info)
    s = (vol_t / v) ** (1.0 / 3.0)
    r = r * s
    v2 = float(fan_vol_area(d, f, r[:, None])[0][0])
    info.update(
        {
            "status": "ok",
            "scale": float(s),
            "volume": v2,
            "volume_rel_error": v2 / vol_t - 1.0,
        }
    )
    return (r, info)


def _fan_volume(dirs: np.ndarray, faces: np.ndarray, radii: np.ndarray) -> float:
    return float(fan_vol_area(dirs, faces, np.asarray(radii, float)[:, None])[0][0])


def wall_radial(
    dirs: np.ndarray, normals: np.ndarray, offsets: np.ndarray, anchor: np.ndarray
) -> np.ndarray:
    d = np.asarray(dirs, float)
    n = np.asarray(normals, float)
    off = np.asarray(offsets, float)
    c = np.asarray(anchor, float).reshape(3)
    dot = d @ n.T
    ok = dot > 1e-12
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ok, (off[None, :] - n @ c) / np.where(ok, dot, 1.0), np.inf)
    return t.min(axis=1)


def _strict_wall_contact(
    world: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    r_eq: float,
    *,
    angle_deg: float = CONTACT_ANGLE_DEG,
    dist_rel: float = CONTACT_DIST_REL,
) -> float:
    f = np.asarray(faces, np.int64)
    tri = np.asarray(world, float)[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    total = float(area.sum())
    if total <= 0.0:
        return 0.0
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    centres = tri.mean(axis=1)
    nrm = np.asarray(normals, float)
    off = np.asarray(offsets, float)
    parallel = np.abs(n @ nrm.T) >= np.cos(np.deg2rad(float(angle_deg)))
    dist = np.abs(nrm @ centres.T - off[:, None])
    on_plane = (dist <= float(dist_rel) * max(float(r_eq), 1e-30)).any(axis=0)
    return float(area[parallel.any(axis=1) & on_plane].sum() / total)


def _batch_contact(
    world: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    r_eq: float,
    *,
    angle_deg: float = CONTACT_ANGLE_DEG,
    dist_rel: float = CONTACT_DIST_REL,
) -> np.ndarray:
    f = np.asarray(faces, np.int64)
    nrm = np.asarray(normals, float)
    off = np.asarray(offsets, float)
    cos_lim = float(np.cos(np.deg2rad(float(angle_deg))))
    dist_lim = float(dist_rel) * max(float(r_eq), 1e-30)
    out = np.zeros(len(world), float)
    for s in range(0, len(world), _CHUNK):
        w = world[s : s + _CHUNK]
        tri = w[:, f]
        cr = np.cross(tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0])
        ln = np.sqrt(np.einsum("kfc,kfc->kf", cr, cr))
        area = 0.5 * ln
        tot = area.sum(axis=1)
        fn = (cr / np.maximum(ln, 1e-30)[..., None]).reshape(-1, 3)
        par = (
            np.abs(fn @ nrm.T).reshape(w.shape[0], f.shape[0], nrm.shape[0]) >= cos_lim
        ).any(axis=2)
        cen = tri.mean(axis=2).reshape(-1, 3)
        dist = np.abs(
            (cen @ nrm.T).reshape(w.shape[0], f.shape[0], nrm.shape[0])
            - off[None, None, :]
        )
        on_plane = (dist <= dist_lim).any(axis=2)
        mask = par & on_plane
        out[s : s + _CHUNK] = np.where(
            tot > 0.0, (area * mask).sum(axis=1) / np.maximum(tot, 1e-30), 0.0
        )
    return out


def _form_ratios(world: np.ndarray, faces: np.ndarray) -> tuple[float, float]:
    e, f = compute_target_form_ratios(
        np.asarray(world, float), np.asarray(faces, np.int64)
    )
    return (float(e), float(f))


def close_volume_wall_affine(
    dirs: np.ndarray,
    faces: np.ndarray,
    radii: np.ndarray,
    volume: float,
    *,
    normals: np.ndarray,
    offsets: np.ndarray,
    anchor: np.ndarray,
    frame: np.ndarray,
    gain_cap: float = 1.6,
    n_pair_samples: int = 9,
    contact_angle_deg: float = CONTACT_ANGLE_DEG,
    contact_dist_rel: float = CONTACT_DIST_REL,
    dir_contact_scale: float = DIR_CONTACT_SCALE,
    form_drift_cap: float | None = 0.02,
    max_form_evals: int = 3,
) -> tuple[np.ndarray, dict]:
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    r = np.asarray(radii, float)
    nrm = np.asarray(normals, float)
    off = np.asarray(offsets, float)
    c = np.asarray(anchor, float).reshape(3)
    rot = np.asarray(frame, float)
    vol_t = float(volume)
    v0 = _fan_volume(d, f, r)
    nan = float("nan")
    info: dict = {
        "status": "invalid",
        "strategy": "none",
        "a": [1.0, 1.0, 1.0],
        "det": 1.0,
        "closure_scale": 1.0,
        "volume": v0,
        "volume_rel_error": nan,
        "wall_contact_area_frac": nan,
        "dir_wall_contact_frac": nan,
        "r_over_wall_p50": nan,
        "r_over_wall_p95": nan,
        "e_drift": nan,
        "f_drift": nan,
        "form_drift": nan,
        "uniform_contact_area_frac": nan,
        "uniform_dir_wall_contact_frac": nan,
        "candidates_tried": 0,
        "candidates_feasible": 0,
        "containment_ok": False,
        "wall_violation_max": nan,
    }
    if (
        r.size == 0
        or not np.isfinite(vol_t)
        or vol_t <= 0.0
        or (not np.isfinite(v0))
        or (v0 <= 0.0)
    ):
        return (r.copy(), info)
    if float(r.min()) <= 0.0 or not np.all(np.isfinite(r)):
        return (r.copy(), info)
    log_ratio = float(np.log(vol_t / v0))
    log_cap = float(abs(np.log(float(gain_cap)))) if float(gain_cap) > 0.0 else np.inf
    r_eq = (3.0 * vol_t / (4.0 * np.pi)) ** (1.0 / 3.0)
    d_local = d @ rot
    wall = wall_radial(d, nrm, off, c)
    names: list[str] = []
    logs_list: list[np.ndarray] = []
    for k in range(3):
        lg = np.zeros(3)
        lg[k] = log_ratio
        names.append(f"S1_axis{k}")
        logs_list.append(lg)
    pair_grid = (
        np.linspace(-log_cap, log_cap, int(max(n_pair_samples, 2)))
        if np.isfinite(log_cap)
        else np.zeros(1)
    )
    for i, j in ((0, 1), (0, 2), (1, 2)):
        k = 3 - i - j
        for lt in pair_grid:
            lg = np.zeros(3)
            lg[i] = lg[j] = float(lt)
            lg[k] = log_ratio - 2.0 * float(lt)
            names.append(f"S2_pair{i}{j}")
            logs_list.append(lg)
    names.append("uniform")
    logs_list.append(np.full(3, log_ratio / 3.0))
    a_mat = np.exp(np.asarray(logs_list, float))
    inside_cap = np.all(np.abs(np.asarray(logs_list, float)) <= log_cap + 1e-12, axis=1)
    stretched = d_local[None, :, :] * a_mat[:, None, :]
    gain = np.linalg.norm(stretched, axis=2)
    r_raw = r[None, :] * gain
    r_fin = np.empty_like(r_raw)
    closure_scale = np.ones(len(names), float)
    v_raw = np.empty(len(names), float)
    for k in range(len(names)):
        vk = _fan_volume(d, f, r_raw[k])
        v_raw[k] = vk
        if not np.isfinite(vk) or vk <= 0.0:
            r_fin[k] = r_raw[k]
            continue
        sk = (vol_t / vk) ** (1.0 / 3.0)
        closure_scale[k] = sk
        r_fin[k] = r_raw[k] * sk
    world_all = c[None, None, :] + r_fin[:, :, None] * d[None, :, :]
    proj = (world_all.reshape(-1, 3) @ nrm.T).reshape(len(names), len(d), len(off))
    viol_all = np.max(proj - off[None, None, :], axis=(1, 2))
    feasible = (
        inside_cap
        & (viol_all <= CONTAINMENT_TOL)
        & np.all(r_fin > 0.0, axis=1)
        & np.all(np.isfinite(r_fin), axis=1)
    )
    info["candidates_tried"] = int(len(names))
    info["candidates_feasible"] = int(feasible.sum())
    uniform_idx = len(names) - 1
    if not feasible[uniform_idx]:
        info["status"] = "infeasible"
        return (r.copy(), info)
    idx = np.nonzero(feasible)[0]
    a_f = a_mat[idx]
    r_new = r_fin[idx]
    world = world_all[idx]
    contact = _batch_contact(
        world, f, nrm, off, r_eq, angle_deg=contact_angle_deg, dist_rel=contact_dist_rel
    )
    dir_contact = np.mean(
        r_new >= float(dir_contact_scale) * np.maximum(wall, 1e-30)[None, :], axis=1
    )
    ratio = r_new / np.maximum(wall, 1e-30)[None, :]
    u_local = int(np.nonzero(idx == uniform_idx)[0][0])
    info["uniform_contact_area_frac"] = float(contact[u_local])
    info["uniform_dir_wall_contact_frac"] = float(dir_contact[u_local])
    best_contact = float(contact.max())
    tie0 = np.nonzero(contact >= best_contact - 1e-12)[0]
    dir_tie0 = dir_contact[tie0]
    best_dir = float(dir_tie0.max())
    tie = tie0[dir_tie0 >= best_dir - 1e-12]
    info["tie_contact_count"] = int(len(tie0))
    info["tie_dir_count"] = int(len(tie))
    e_drift = f_drift = form_drift = 0.0
    info["form_evals"] = 0
    best = u_local
    if u_local not in tie.tolist():
        log_eff = np.log(np.maximum(a_f * closure_scale[idx][:, None], 1e-12))
        proxy = np.max(np.abs(log_eff), axis=1)
        order = tie[np.argsort(proxy[tie])][: max(int(max_form_evals), 1)]
        e0, f0 = _form_ratios(world[u_local], f)
        info["form_evals"] = int(len(order))
        best_drift = np.inf
        best = int(order[0])
        for t in order.tolist():
            e, fr = _form_ratios(world[t], f)
            drift = abs(float(np.log(max(e, 1e-12) / max(e0, 1e-12)))) + abs(
                float(np.log(max(fr, 1e-12) / max(f0, 1e-12)))
            )
            if drift < best_drift - 1e-15:
                best, best_drift = (int(t), float(drift))
                e_drift = e / max(e0, 1e-12) - 1.0
                f_drift = fr / max(f0, 1e-12) - 1.0
        form_drift = float(best_drift)
        if form_drift_cap is not None and form_drift > float(form_drift_cap):
            info["form_drift_guard_rejected"] = str(names[idx[best]])
            best = u_local
            e_drift = f_drift = form_drift = 0.0
    if idx[best] == uniform_idx:
        radii_new, _iso = close_volume_isotropic(r, vol_t, d, f)
    else:
        radii_new = np.asarray(r_new[best], float)
    _vol, area = fan_vol_area(d, f, radii_new[:, None])
    v2 = float(_vol[0])
    a_best = np.asarray(a_mat[idx[best]], float)
    info.update(
        {
            "status": "ok",
            "strategy": str(names[idx[best]]),
            "a": [float(x) for x in a_best],
            "det": float(np.prod(a_best)),
            "closure_scale": float(closure_scale[idx[best]]),
            "volume": v2,
            "volume_rel_error": v2 / vol_t - 1.0,
            "wall_contact_area_frac": float(contact[best]),
            "dir_wall_contact_frac": float(dir_contact[best]),
            "r_over_wall_p50": float(np.median(ratio[best])),
            "r_over_wall_p95": float(np.quantile(ratio[best], 0.95)),
            "e_drift": float(e_drift),
            "f_drift": float(f_drift),
            "form_drift": float(form_drift),
            "containment_ok": True,
            "wall_violation_max": float(viol_all[idx[best]]),
            "sphericity": float(
                (36.0 * np.pi * v2 * v2) ** (1.0 / 3.0) / max(float(area[0]), 1e-30)
            ),
        }
    )
    return (radii_new, info)
