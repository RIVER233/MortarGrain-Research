from __future__ import annotations
import numpy as np
from laguerre_core.free_domain._carve import fan_vol_area

__all__ = [
    "adjacent_normal_angles",
    "convex_hull_deficit",
    "dihedral_angles",
    "dihedral_sharp_share",
    "hull_recess_stats",
]


def convex_hull_deficit(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> float:
    from scipy.spatial import ConvexHull

    r = np.asarray(radii, float)
    pts = r[:, None] * np.asarray(dirs, float)
    vol, _ = fan_vol_area(
        np.asarray(dirs, float), np.asarray(faces, np.int64), r[:, None]
    )
    hull = ConvexHull(pts)
    r_eq = (3.0 * float(vol[0]) / (4.0 * np.pi)) ** (1.0 / 3.0)
    return max(0.0, float(hull.volume) - float(vol[0])) / max(
        float(hull.area) * r_eq, 1e-30
    )


def hull_recess_stats(radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray) -> dict:
    from scipy.spatial import ConvexHull

    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    r = np.asarray(radii, float)
    if r.size == 0 or float(r.min()) <= 1e-30:
        nan = float("nan")
        return {
            "mean": nan,
            "median": nan,
            "p90": nan,
            "p99": nan,
            "max": nan,
            "r_eq_mm": nan,
            "area_frac_over": {},
        }
    pts = r[:, None] * d
    vol, _ = fan_vol_area(d, f, r[:, None])
    r_eq = float((3.0 * float(vol[0]) / (4.0 * np.pi)) ** (1.0 / 3.0))
    hull = ConvexHull(pts)
    n = hull.equations[:, :3]
    off = -hull.equations[:, 3]
    ray = d @ n.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = off[None, :] / ray
    t[~(ray > 1e-12)] = np.inf
    r_hull = np.min(t, axis=1)
    gap = (r_hull - r) / max(r_eq, 1e-30)
    w = r_hull**2
    return {
        "mean": float(np.sum(w * gap) / max(np.sum(w), 1e-30)),
        "median": float(np.median(gap)),
        "p90": float(np.quantile(gap, 0.9)),
        "p99": float(np.quantile(gap, 0.99)),
        "max": float(gap.max()),
        "r_eq_mm": r_eq,
        "area_frac_over": {
            str(thr): float(np.sum(w * (gap > thr)) / max(np.sum(w), 1e-30))
            for thr in (0.005, 0.01, 0.02)
        },
    }


def _dihedral_pairs(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(faces, np.int64)
    table: dict[tuple[int, int], list[int]] = {}
    for t, (a, b, c) in enumerate(f):
        for x, y in ((a, b), (b, c), (c, a)):
            key = (int(x), int(y)) if x < y else (int(y), int(x))
            table.setdefault(key, []).append(int(t))
    e0, e1 = ([], [])
    for ts in table.values():
        if len(ts) == 2:
            e0.append(ts[0])
            e1.append(ts[1])
    return (np.asarray(e0, np.int64), np.asarray(e1, np.int64))


def _face_normals(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(radii, float)
    tri = (r[:, None] * np.asarray(dirs, float))[np.asarray(faces, np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    return (n, area)


def adjacent_normal_angles(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    n, _a = _face_normals(radii, dirs, faces)
    i0, i1 = _dihedral_pairs(faces)
    if i0.size == 0:
        return np.zeros(0, float)
    cos = np.clip(np.einsum("ij,ij->i", n[i0], n[i1]), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def dihedral_angles(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    return 180.0 - adjacent_normal_angles(radii, dirs, faces)


def dihedral_sharp_share(
    radii: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    threshold_deg: float = 120.0,
) -> float:
    ang = dihedral_angles(radii, dirs, faces)
    if ang.size == 0:
        return 0.0
    _n, area = _face_normals(radii, dirs, faces)
    i0, i1 = _dihedral_pairs(faces)
    w = 0.5 * (area[i0] + area[i1])
    tot = float(w.sum())
    if tot <= 0.0:
        return 0.0
    return float(w[ang < float(threshold_deg)].sum() / tot)
