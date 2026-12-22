from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree
from laguerre_core.free_domain._obstacles import ObstacleSet

__all__ = [
    "KinkRepair",
    "LocalCell",
    "LocalProbe",
    "kink_kick",
    "local_free_volume",
    "weight_window",
]
_TOL = 1e-09


@dataclass(frozen=True)
class LocalCell:
    index: int
    volume: float
    unclipped: float
    site_inside: bool
    n_planes: int
    n_neighbours: int
    n_refine: int
    empty: bool


class LocalProbe:
    def __init__(
        self,
        points: np.ndarray,
        weights: np.ndarray,
        obstacles: ObstacleSet,
        box: float,
        *,
        max_neighbours: int = 64,
    ) -> None:
        self.points = np.ascontiguousarray(points, dtype=float)
        self.weights = np.ascontiguousarray(weights, dtype=float)
        self.obstacles = obstacles
        self.box = float(box)
        self.max_neighbours = int(max_neighbours)
        if len(self.points) != len(self.weights):
            raise ValueError(f"{len(self.points)} sites vs {len(self.weights)} weights")
        if np.any(self.obstacles.kind == 0):
            raise NotImplementedError(
                "the local probe needs polytope bodies (ObstacleSet.body_halfspaces); the ellipsoid body route has no halfspace form"
            )
        self._tree = cKDTree(self.points)
        self._near_cache: dict[int, np.ndarray] = {}

    def __call__(self, index: int, *, dw: float = 0.0) -> LocalCell:
        return self.measure(index, dw=dw)

    def step(self, index: int) -> float:
        d = np.atleast_1d(self._tree.query(self.points[int(index)], k=2)[0])
        return float(d[1] ** 2) if len(d) > 1 else 0.0

    def with_weights(self, weights: np.ndarray) -> LocalProbe:
        out = object.__new__(LocalProbe)
        out.__dict__.update(self.__dict__)
        out.weights = np.ascontiguousarray(weights, dtype=float)
        if len(out.weights) != len(self.points):
            raise ValueError(f"{len(out.weights)} weights vs {len(self.points)} sites")
        return out

    def measure(self, index: int, *, dw: float = 0.0) -> LocalCell:
        i = int(index)
        x_i = self.points[i]
        w_i = self.weights[i] + float(dw)
        n_site = min(self.max_neighbours, len(self.points) - 1)
        if n_site <= 0:
            raise ValueError("a single site has no cell")
        dist, nb = self._tree.query(x_i, k=n_site + 1)
        nb = np.atleast_1d(nb)[1:]
        chosen = list(map(int, nb))
        n_refine = 0
        for _ in range(4):
            n, b, info = self._halfspaces(i, x_i, w_i, chosen)
            cell = _intersect(n, b, info["interior"])
            if cell is None:
                return LocalCell(
                    i, 0.0, 0.0, False, len(b), len(chosen), n_refine, True
                )
            verts, unclipped = cell
            extra = self._violators(verts, i, w_i, chosen)
            if not extra:
                break
            chosen.extend(extra)
            n_refine += 1
        inside = bool(np.all(x_i @ n.T - b <= 1e-07 + _TOL))
        bodies = self._bodies_for(verts, i)
        free = _free_volume(n, b, verts, bodies, self.obstacles)
        return LocalCell(
            i,
            float(free),
            float(unclipped),
            inside,
            len(b),
            len(chosen),
            n_refine,
            False,
        )

    def window(self, index: int, target: float, *, n_scale: int = 8) -> dict:
        return weight_window(self, index, target, n_scale=n_scale)

    def _halfspaces(
        self, i: int, x_i: np.ndarray, w_i: float, chosen: list[int]
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        pts, wts = (self.points, self.weights)
        j = np.asarray(chosen, dtype=np.int64)
        x_j = pts[j]
        n = 2.0 * (x_j - x_i)
        b = np.einsum("ij,ij->i", x_j, x_j) - float(x_i @ x_i) - (wts[j] - w_i)
        n = np.vstack([n, _BOX_N, -_BOX_N])
        b = np.concatenate([b, np.full(3, self.box), np.zeros(3)])
        return (n, b, {"interior": x_i})

    def _violators(
        self, verts: np.ndarray, i: int, w_i: float, chosen: list[int]
    ) -> list[int]:
        x_i = self.points[i]
        d, nb = self._tree.query(
            x_i, k=min(len(self.points), self.max_neighbours * 8 + 1)
        )
        order = np.atleast_1d(nb)[1:]
        cand = [int(k) for k in order if int(k) not in set(chosen)]
        if not cand:
            return []
        j = np.asarray(cand, dtype=np.int64)
        x_j = self.points[j]
        n = 2.0 * (x_j - x_i)
        b = np.einsum("ij,ij->i", x_j, x_j) - float(x_i @ x_i) - (self.weights[j] - w_i)
        viol = (verts @ n.T - b > 1e-07).any(axis=0)
        return [cand[k] for k in np.flatnonzero(viol)]

    def _body_distances(self, site: int) -> np.ndarray:
        k = int(site)
        d = self._near_cache.get(k)
        if d is None:
            p = self.points[k : k + 1]
            d = np.array(
                [
                    float(self.obstacles.distances(p, j)[0])
                    for j in range(self.obstacles.n)
                ],
                dtype=float,
            )
            self._near_cache[k] = d
        return d

    def _near_bodies(self, site: int, radius: float) -> list[int]:
        return [
            int(k) for k in np.flatnonzero(self._body_distances(site) <= radius + 1e-09)
        ]

    def _bodies_for(self, verts: np.ndarray, site: int) -> list[int]:
        r = float(np.linalg.norm(verts - self.points[int(site)], axis=1).max())
        near = set(self._near_bodies(site, r))
        extra = {
            int(k)
            for k in range(self.obstacles.n)
            if float(self.obstacles.distances(verts, int(k)).min()) <= r
        }
        return sorted(near | extra)


_BOX_N = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _intersect(
    n: np.ndarray, b: np.ndarray, interior_hint: np.ndarray
) -> tuple[np.ndarray, float] | None:
    a_ub = np.hstack([n, np.ones((len(n), 1))])
    res = linprog(
        c=np.array([0.0, 0.0, 0.0, -1.0]),
        A_ub=a_ub,
        b_ub=b,
        bounds=[(None, None)] * 3 + [(0.0, None)],
        method="highs",
    )
    if not res.success or res.x is None or res.x[3] <= 1e-12:
        return None
    x0 = np.asarray(res.x[:3], dtype=float)
    try:
        hs = HalfspaceIntersection(np.hstack([n, -b[:, None]]), x0)
    except Exception:
        try:
            hs = HalfspaceIntersection(
                np.hstack([n, -b[:, None]]), 0.5 * (x0 + interior_hint)
            )
        except Exception:
            return None
    verts = np.asarray(hs.intersections, dtype=float)
    if len(verts) < 4:
        return (verts, 0.0)
    try:
        return (verts, float(ConvexHull(verts).volume))
    except Exception:
        return (verts, 0.0)


def _free_volume(
    n: np.ndarray,
    b: np.ndarray,
    verts: np.ndarray,
    bodies: list[int],
    obstacles: ObstacleSet,
) -> float:
    if len(verts) < 4:
        return 0.0
    try:
        unclipped = float(ConvexHull(verts).volume)
    except Exception:
        return 0.0
    hint = verts.mean(axis=0)
    free = unclipped
    for k in bodies:
        bn, bd = obstacles.body_halfspaces(int(k))
        out = _intersect(np.vstack([n, bn]), np.concatenate([b, bd]), hint)
        if out is not None:
            free -= float(out[1])
    return float(max(free, 0.0))


def local_free_volume(
    index: int,
    points: np.ndarray,
    weights: np.ndarray,
    obstacles: ObstacleSet,
    box: float,
    *,
    dw: float = 0.0,
    max_neighbours: int = 64,
) -> LocalCell:
    return LocalProbe(points, weights, obstacles, box, max_neighbours=max_neighbours)(
        index, dw=dw
    )


def weight_window(
    probe: LocalProbe, index: int, target: float, *, n_scale: int = 8
) -> dict:
    i = int(index)
    step = probe.step(i)
    if step <= 0.0:
        step = 1.0
    deltas = np.linspace(-n_scale, n_scale, 4 * n_scale + 1) * step / 4.0
    vol = np.array([probe.measure(i, dw=float(dw)).volume for dw in deltas])
    pos = vol[vol > 0.0]
    return {
        "index": i,
        "target": float(target),
        "step_mm2": step,
        "dw": deltas,
        "free_volume": vol,
        "lo": float(pos.min()) if pos.size else 0.0,
        "hi": float(vol.max()),
        "reachable": bool(
            pos.size and float(pos.min()) <= float(target) <= float(vol.max())
        ),
        "cliff": bool(pos.size and float(pos.min()) > float(target)),
    }


@dataclass(frozen=True)
class KinkRepair:
    index: int
    reachable: bool
    dw: float
    lo: float
    free_at_dw: float
    target: float
    n_probe: int


def kink_kick(
    probe: LocalProbe,
    index: int,
    target: float,
    *,
    max_expand: float = 1024.0,
    margin: float = 0.25,
    n_bisect: int = 14,
) -> KinkRepair:
    i = int(index)
    step = probe.step(i)
    if step <= 0.0:
        return KinkRepair(i, False, 0.0, 0.0, 0.0, float(target), 0)
    need = float(target) * (1.0 - 0.001)
    n, hi = (0, None)
    k = 1.0
    prev = 0.0
    while k <= float(max_expand):
        n += 1
        if probe.measure(i, dw=k * step).volume >= need:
            hi = k * step
            break
        prev = k
        k *= 2.0
    if hi is None and prev < float(max_expand):
        n += 1
        if probe.measure(i, dw=float(max_expand) * step).volume >= need:
            hi = float(max_expand) * step
    if hi is None:
        best = 0.0
        for kk in (0.5, 1.0, 2.0, 4.0, float(max_expand)):
            n += 1
            best = max(best, probe.measure(i, dw=kk * step).volume)
        return KinkRepair(i, False, 0.0, float(best), 0.0, float(target), n)
    a, b = (0.0, hi)
    for _ in range(max(int(n_bisect), 1)):
        m = 0.5 * (a + b)
        n += 1
        if probe.measure(i, dw=m).volume >= need:
            b = m
        else:
            a = m
    dw = b + float(margin) * step
    kicked = probe.measure(i, dw=dw)
    n += 1
    return KinkRepair(
        i,
        bool(kicked.volume >= need),
        float(dw),
        float(kicked.volume),
        float(kicked.volume),
        float(target),
        n,
    )
