from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._carve import fan_vol_area
from laguerre_core.free_domain._surface_spectrum import radial_from_mesh

TEXTURE_AMPLITUDES = (0.05, 0.035, 0.025, 0.015)
SPIKINESS_MAX = 1.25


def is_watertight(faces: np.ndarray) -> bool:
    f = np.asarray(faces, np.int64)
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cnt == 2))


def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    t = v[f]
    return abs(
        float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)
    )


def smooth_sphere_field(
    dirs: np.ndarray,
    seed: int,
    *,
    n_modes: int = 8,
    k_lo: float = 0.6,
    k_hi: float = 1.8,
) -> np.ndarray:
    u = np.asarray(dirs, float)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-30)
    rng = np.random.default_rng(int(seed))
    kd = rng.normal(size=(int(n_modes), 3))
    kd /= np.maximum(np.linalg.norm(kd, axis=1, keepdims=True), 1e-30)
    km = rng.uniform(float(k_lo), float(k_hi), size=(int(n_modes), 1))
    ph = rng.uniform(0.0, 2.0 * np.pi, size=(int(n_modes), 1))
    h = np.cos(u @ (kd * km).T + ph.T).sum(axis=1)
    h = h - h.mean()
    coef, *_ = np.linalg.lstsq(u, h, rcond=None)
    h = h - u @ coef
    s = float(h.std())
    return h / s if s > 0.0 else h


def _ring_neighbours(faces: np.ndarray, n: int) -> list[np.ndarray]:
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in e:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    return [
        np.asarray(sorted(set(x)), np.int64) if x else np.zeros(0, np.int64)
        for x in adj
    ]


def smooth_radial(
    radii: np.ndarray, neighbours: list[np.ndarray], iters: int = 2, lam: float = 0.5
) -> np.ndarray:
    r = np.asarray(radii, float).copy()
    for _ in range(max(0, int(iters))):
        rn = r.copy()
        for i, ns in enumerate(neighbours):
            if len(ns):
                rn[i] = r[i] + float(lam) * (float(np.mean(r[ns])) - r[i])
        r = rn
    return r


def spikiness(radii: np.ndarray, neighbours: list[np.ndarray]) -> np.ndarray:
    r = np.asarray(radii, float)
    out = np.ones_like(r)
    for i, ns in enumerate(neighbours):
        if len(ns):
            out[i] = r[i] / max(float(np.mean(r[ns])), 1e-30)
    return out


def max_halfspace_violation(
    vertices: np.ndarray, normals: np.ndarray, offsets: np.ndarray
) -> float:
    proj = (
        np.asarray(vertices, float) @ np.asarray(normals, float).T
        - np.asarray(offsets, float)[None, :]
    )
    return float(proj.max()) if proj.size else 0.0


def star_volume(dirs: np.ndarray, faces: np.ndarray, radii: np.ndarray) -> float:
    vol = fan_vol_area(
        np.asarray(dirs, float),
        np.asarray(faces, np.int64),
        np.asarray(radii, float)[:, None],
    )[0]
    return float(np.asarray(vol).reshape(-1)[0])


def texture_native_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    wall: np.ndarray,
    dirs: np.ndarray,
    sphere_faces: np.ndarray,
    target_volume: float,
    seed: int,
    amplitudes: tuple[float, ...] = TEXTURE_AMPLITUDES,
    tol_rel: float = 1e-06,
    max_s: float = 4.0,
    bisect_iters: int = 80,
    spikiness_max: float = SPIKINESS_MAX,
) -> tuple[np.ndarray, np.ndarray, dict]:
    v0 = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    d = np.asarray(dirs, float)
    sf = np.asarray(sphere_faces, np.int64)
    vol_t = float(target_volume)
    info: dict = {
        "applied": False,
        "amplitude": 0.0,
        "scale": 0.0,
        "reason": "",
        "volume_error": np.nan,
        "wall_contact_share": np.nan,
        "spikiness_p99": np.nan,
        "capacity_limited": False,
        "deficit_mm3": 0.0,
    }
    if vol_t <= 0.0 or len(v0) < 4 or len(f) < 4:
        info["reason"] = "degenerate_input"
        return (v0, f, info)
    if not is_watertight(f):
        info["reason"] = "not_watertight"
        return (v0, f, info)
    if mesh_volume(v0, f) <= 0.0:
        info["reason"] = "non_positive_volume"
        return (v0, f, info)
    w = np.asarray(wall, float)
    if w.shape != (len(d),) or not np.all(np.isfinite(w)) or float(w.max()) <= 0.0:
        info["reason"] = "no_free_domain"
        return (v0, f, info)
    c = v0.mean(axis=0)
    r0 = radial_from_mesh(d, v0 - c, f, origin=np.zeros(3))
    ok = np.isfinite(r0) & (r0 > 0.0)
    if float(ok.mean()) < 0.99:
        info["reason"] = "not_star_shaped"
        return (v0, f, info)
    r0 = np.where(ok, r0, 0.0)
    h = smooth_sphere_field(d, int(seed))
    neigh = _ring_neighbours(sf, len(d))
    w_vol = star_volume(d, sf, w)
    capacity_limited = w_vol < vol_t * (1.0 - 1e-09)
    if capacity_limited:
        info["reason"] = "room_short_solver"
        info.update(
            wall_vol_mm3=float(w_vol),
            vol_t_mm3=float(vol_t),
            capacity_limited=True,
            deficit_mm3=float(vol_t - w_vol),
        )
        return (v0, f, info)
    vol_eff = vol_t
    sp_base = float(np.quantile(spikiness(r0, neigh), 0.99))
    gate = max(float(spikiness_max), sp_base * 1.02)
    info.update(
        r0_ok=float(ok.mean()),
        wall_vol_mm3=float(w_vol),
        vol_t_mm3=float(vol_t),
        vol_eff_mm3=float(vol_eff),
        capacity_limited=bool(capacity_limited),
    )
    best = None
    best_reason = "amplitude_exhausted"
    for amp in amplitudes:
        raw = r0 * (1.0 + float(amp) * h)
        for iters in (2, 3, 4):
            q = smooth_radial(raw, neigh, iters=iters, lam=0.5)
            if np.any(q <= 0.0):
                continue

            def vol_at(s: float) -> float:
                return star_volume(d, sf, np.minimum(w, float(s) * q))

            v_lo, v_hi = (vol_at(0.001), vol_at(max_s))
            if not v_lo < vol_eff < v_hi:
                if v_hi <= vol_eff:
                    best_reason = "room_capacity"
                continue
            lo, hi = (0.001, float(max_s))
            for _ in range(int(bisect_iters)):
                mid = 0.5 * (lo + hi)
                if vol_at(mid) < vol_eff:
                    lo = mid
                else:
                    hi = mid
            s = 0.5 * (lo + hi)
            r = np.minimum(w, s * q)
            v_out = vol_at(s)
            if abs(v_out / vol_eff - 1.0) > max(float(tol_rel), 1e-12):
                best_reason = "volume_closure"
                continue
            sp99 = float(np.quantile(spikiness(r, neigh), 0.99))
            score = max(0.0, sp99 - gate)
            cand = {
                "applied": True,
                "amplitude": float(amp),
                "scale": float(s),
                "smooth_iters": int(iters),
                "volume_error": float(v_out / vol_t - 1.0),
                "wall_contact_share": float(np.mean(r >= 0.999 * w)),
                "spikiness_p99": sp99,
                "spikiness_base_p99": sp_base,
                "capacity_limited": bool(capacity_limited),
                "deficit_mm3": float(max(0.0, vol_t - v_out)),
                "reason": "capacity_limited"
                if capacity_limited
                else "ok"
                if score <= 0.0
                else "spiky_relaxed",
            }
            if best is None or score < best[0]:
                best = (score, r, cand)
            if score <= 0.0:
                break
        if best is not None and best[0] <= 0.0:
            break
    if best is not None:
        _score, r, info = best
        return (c + r[:, None] * d, sf, info)
    info["reason"] = best_reason
    return (v0, f, info)
