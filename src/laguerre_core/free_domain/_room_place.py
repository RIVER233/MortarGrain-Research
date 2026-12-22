from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

__all__ = [
    "RoomPlacement",
    "best_placement",
    "cell_halfspaces",
    "max_homothetic",
    "rotation_bank",
    "support_values",
]


@dataclass(frozen=True)
class RoomPlacement:
    scale: float
    rotation: np.ndarray
    shift: np.ndarray
    rotation_index: int
    n_lp: int
    residual: float


def cell_halfspaces(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hull = ConvexHull(np.asarray(vertices, float))
    return (hull.equations[:, :3], -hull.equations[:, 3])


def support_values(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    return (np.asarray(points, float) @ np.asarray(normals, float).T).max(axis=0)


def min_support_values(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    return (np.asarray(points, float) @ np.asarray(normals, float).T).min(axis=0)


def max_homothetic(
    normals: np.ndarray,
    offsets: np.ndarray,
    support: np.ndarray,
    *,
    anchor: np.ndarray,
    film: float | None = None,
    escape_normals: np.ndarray | None = None,
    escape_offsets: np.ndarray | None = None,
    escape_min_support: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    n_pl = np.asarray(normals, float)
    b = np.asarray(offsets, float) - n_pl @ np.asarray(anchor, float)
    a_ub = np.column_stack([np.asarray(support, float), n_pl])
    b_ub = b.copy()
    bounds = [(0.0, None), (-np.inf, np.inf), (-np.inf, np.inf), (-np.inf, np.inf)]
    if escape_normals is not None and len(np.asarray(escape_normals)):
        ne = np.asarray(escape_normals, float)
        de = np.asarray(escape_offsets, float)
        a_ub = np.vstack(
            [a_ub, np.column_stack([-np.asarray(escape_min_support, float), -ne])]
        )
        b_ub = np.concatenate([b_ub, ne @ np.asarray(anchor, float) - de])
    if film is not None:
        ub = np.zeros((3, 4))
        ub[:, 1:] = np.eye(3)
        lb = np.zeros((3, 4))
        lb[:, 1:] = -np.eye(3)
        a_ub = np.vstack([a_ub, ub, lb])
        b_ub = np.concatenate([b_ub, np.full(3, float(film)), np.full(3, float(film))])
        bounds = [(0.0, None), (-film, film), (-film, film), (-film, film)]
    res = linprog(
        [-1.0, 0.0, 0.0, 0.0], A_ub=a_ub, b_ub=b_ub, bounds=bounds, method="highs"
    )
    if not res.success:
        return (float("nan"), np.full(3, np.nan))
    return (float(res.x[0]), np.asarray(res.x[1:], float))


def rotation_bank(n: int, seed: int = 0) -> np.ndarray:
    if n <= 0:
        return np.zeros((0, 3, 3))
    rng = np.random.default_rng(int(seed) & 4294967295)
    q, r = np.linalg.qr(rng.standard_normal((int(n), 3, 3)))
    q = q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]
    flip = np.linalg.det(q) < 0
    q[flip, :, 0] *= -1.0
    return q


def best_placement(
    points: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    *,
    anchor: np.ndarray,
    film: float | None = None,
    rotations: np.ndarray | None = None,
    escape_normals: np.ndarray | None = None,
    escape_offsets: np.ndarray | None = None,
) -> RoomPlacement:
    pts = np.asarray(points, float)
    anchor = np.asarray(anchor, float)
    n_pl = np.asarray(normals, float)
    off = np.asarray(offsets, float)
    cands = np.zeros((0, 3, 3)) if rotations is None else np.asarray(rotations, float)
    esc_n = None if escape_normals is None else np.asarray(escape_normals, float)
    esc_d = None if escape_offsets is None else np.asarray(escape_offsets, float)
    has_esc = esc_n is not None and len(esc_n) > 0
    best = None
    n_lp = 0
    for idx, rot in enumerate([np.eye(3), *list(cands)]):
        world = pts @ rot.T
        s, shift = max_homothetic(
            n_pl,
            off,
            support_values(world, n_pl),
            anchor=anchor,
            film=film,
            escape_normals=esc_n,
            escape_offsets=esc_d,
            escape_min_support=min_support_values(world, esc_n) if has_esc else None,
        )
        n_lp += 1
        if not np.isfinite(s):
            continue
        if best is None or s > best[0]:
            best = (s, rot, shift, idx - 1)
    if best is None:
        return RoomPlacement(
            float("nan"), np.eye(3), np.full(3, np.nan), -1, n_lp, float("nan")
        )
    s, rot, shift, ridx = best
    world = s * pts @ rot.T + anchor + shift
    residual = float((n_pl @ world.T - off[:, None]).max())
    if has_esc:
        residual = max(residual, float((esc_d - world @ esc_n.T).max()))
    return RoomPlacement(float(s), rot, shift, int(ridx), n_lp, residual)
