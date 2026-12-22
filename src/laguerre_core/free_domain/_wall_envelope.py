from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._bilateral_texture import (
    _face_area_on_wall,
    _ring_neighbours,
)
from laguerre_core.free_domain._carve import CarveResult, fan_vol_area

__all__ = [
    "ANCHOR_DEFAULTS",
    "cap_radial_arms",
    "near_wall_share",
    "room_logs",
    "wall_filling_body",
    "water_filling_extents",
]
ANCHOR_DEFAULTS: dict = {
    "mode": "off",
    "reserve": 0.02,
    "gain_cap": 4.0,
    "contact_scale": 0.97,
    "grid": 5,
    "arm_ratio": 1.6,
    "arm_rounds": 2,
}


def cap_radial_arms(
    wall: np.ndarray, faces: np.ndarray, ratio: float, *, rounds: int = 2
) -> np.ndarray:
    w = np.asarray(wall, float).copy()
    if ratio is None or float(ratio) <= 0.0 or w.size == 0:
        return w
    nbrs = _ring_neighbours(np.asarray(faces, np.int64), len(w))
    cap = float(ratio)
    for _ in range(max(int(rounds), 0)):
        mean = np.array(
            [w[nb].mean() if len(nb) else w[i] for i, nb in enumerate(nbrs)]
        )
        w = np.minimum(w, cap * mean)
    return w


def water_filling_extents(h: np.ndarray, prod_target: float) -> np.ndarray:
    h = np.asarray(h, float)
    lo, hi = (float(h.min()), float(h.max()))
    if float(np.prod(np.minimum(h, hi))) <= float(prod_target):
        return np.minimum(h, hi)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(np.prod(np.minimum(h, mid))) > float(prod_target):
            hi = mid
        else:
            lo = mid
    return np.minimum(h, 0.5 * (lo + hi))


def room_logs(
    dirs: np.ndarray, rot: np.ndarray, wall: np.ndarray, *, s0: float
) -> np.ndarray:
    s = (
        np.asarray(dirs, float)
        @ np.asarray(rot, float)
        * np.asarray(wall, float)[:, None]
    )
    h = np.maximum(0.5 * (s.max(axis=0) - s.min(axis=0)), 1e-12)
    h_target = water_filling_extents(h, float(s0) ** 3 * float(np.prod(h)))
    t = np.maximum(h_target / (float(s0) * h), 1e-12)
    lt = np.log(t)
    return lt - float(lt.mean())


def near_wall_share(
    radii: np.ndarray,
    wall: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    scale: float = 0.985,
) -> float:
    r = np.asarray(radii, float)
    wl = np.asarray(wall, float)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    tri = (r[:, None] * d)[f]
    ar = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    tot = float(ar.sum())
    if tot <= 0.0:
        return 0.0
    touch = (r >= float(scale) * wl).astype(float)
    return float((ar * touch[f].mean(axis=1)).sum() / tot)


def _max_feasible_lambda(body_of, logs: np.ndarray, *, iters: int = 22) -> float | None:
    if body_of(0.0, logs) is None:
        return None
    if body_of(1.0, logs) is not None:
        return 1.0
    lo, hi = (0.0, 1.0)
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if body_of(mid, logs) is not None:
            lo = mid
        else:
            hi = mid
    return float(lo)


def _gain_lambda_cap(logs: np.ndarray, gain_cap: float) -> float:
    L = np.asarray(logs, float)
    spread = float(L.max() - L.min())
    if spread <= 0.0 or gain_cap is None or float(gain_cap) <= 1.0:
        return 1.0
    return float(min(1.0, np.log(float(gain_cap)) / spread))


def wall_filling_body(
    rooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    volume: float,
    target_e: float,
    target_f: float,
    *,
    film_mm: float = 0.0,
    arm_ratio: float = 1.6,
    arm_rounds: int = 2,
    max_bisect: int = 80,
) -> tuple[np.ndarray, np.ndarray, dict] | None:
    from laguerre_core.free_domain._affine_polytope import _measure_form
    from laguerre_core.free_domain._fine_delivery import cell_frame
    from laguerre_core.surface_texture._body_envelope import body_semi_axes

    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    verts, _hf, _normals, _offsets = rooms.hull(int(cell))
    anchor = np.asarray(rooms.centroid[int(cell)], float)
    rot = cell_frame(np.asarray(verts, float))
    vol_t = float(volume)
    wall = np.asarray(rooms.radial(int(cell), d, anchor), float).reshape(-1).copy()
    if float(arm_ratio) > 0.0:
        wall = cap_radial_arms(wall, f, float(arm_ratio), rounds=int(arm_rounds))
    if float(film_mm) > 0.0:
        np.maximum(wall - float(film_mm), 0.0, out=wall)
        r_eq = (3.0 * vol_t / (4.0 * np.pi)) ** (1.0 / 3.0)
        if float(wall.min(initial=0.0)) < 0.05 * float(r_eq):
            return None
    if vol_t <= 0.0 or float(wall.max(initial=0.0)) <= 0.0:
        return None
    v_wall = float(fan_vol_area(d, f, wall[:, None])[0][0])
    if not np.isfinite(v_wall) or v_wall < vol_t:
        return None
    semi = body_semi_axes(vol_t, max(float(target_e), 1.0), max(float(target_f), 1.0))
    loc = d @ rot
    q = 1.0 / np.sqrt(np.maximum(((loc / semi[None, :]) ** 2).sum(axis=1), 1e-300))

    def body(s: float) -> np.ndarray:
        return np.minimum(wall, float(s) * q)

    def vol_of(s: float) -> float:
        return float(fan_vol_area(d, f, body(s)[:, None])[0][0])

    lo, hi = (0.0, 1.0)
    while vol_of(hi) < vol_t and hi < 1000000000000.0:
        hi *= 2.0
    if vol_of(hi) < vol_t:
        return None
    for _ in range(int(max_bisect)):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if vol_of(mid) < vol_t:
            lo = mid
        else:
            hi = mid
    r = body(hi)
    _vol, _area = fan_vol_area(d, f, r[:, None])
    v, area = (float(_vol[0]), float(_area[0]))
    info: dict = {
        "status": "ok_wall_fill",
        "source": "wall_filling_envelope",
        "wall_filling_scale": float(hi),
        "volume": v,
        "volume_rel_error": v / vol_t - 1.0,
        "room_volume": v_wall,
        "room_over_target": v_wall / vol_t,
        "wall_violation_max": float(np.max(r - wall)),
        "wall_contact_area_frac": _face_area_on_wall(r, wall, d, f),
        "contact_dir_share": float(np.mean(r >= 0.97 * np.maximum(wall, 1e-30))),
        "arm_ratio": float(arm_ratio),
        "sphericity": float((36.0 * np.pi * v * v) ** (1.0 / 3.0) / max(area, 1e-30)),
        "seed": 0,
    }
    info["form_measured_e"], info["form_measured_f"] = _measure_form(r, d, f)
    info["carve_result"] = CarveResult(
        radii=r[:, None].astype(np.float32),
        amplitude=np.asarray([0.0], float),
        amplitude_max=np.asarray([0.0], float),
        scale=np.asarray([1.0], float),
        sphericity=np.asarray([info["sphericity"]], float),
        volume=np.asarray([v], float),
        volume_error=np.asarray([info["volume_rel_error"]], float),
        fill=np.asarray([float(np.max(r / np.maximum(wall, 1e-30)))], float),
        inside=np.asarray([True]),
        reached=np.asarray([True]),
        volume_limited=np.asarray([False]),
        groove=np.zeros((len(d), 1), float),
        mtd_over_r=np.asarray([0.0], float),
    )
    return (r, anchor, info)
