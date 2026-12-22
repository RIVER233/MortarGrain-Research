from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import ConvexHull
from laguerre_core.surface_texture._body_envelope import body_semi_axes

__all__ = [
    "MorphologyHull",
    "build_hull_obstacles",
    "hull_from_morphology",
    "fibonacci_directions",
]


def fibonacci_directions(n: int) -> np.ndarray:
    n = int(n)
    if n < 4:
        raise ValueError("a 3-D convex hull needs at least 4 vertices")
    k = np.arange(n, dtype=float) + 0.5
    z = 1.0 - 2.0 * k / n
    phi = np.pi * (1.0 + np.sqrt(5.0)) * k
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _angularity_field(
    directions: np.ndarray, rng: np.random.Generator, ell_max: int = 4
) -> np.ndarray:
    from scipy.special import sph_harm_y

    theta = np.arccos(np.clip(directions[:, 2], -1.0, 1.0))
    phi = np.arctan2(directions[:, 1], directions[:, 0])
    acc = np.zeros(len(directions))
    for ell in range(1, int(ell_max) + 1):
        for m in range(0, ell + 1):
            y = sph_harm_y(ell, m, theta, phi)
            a, b = rng.normal(size=2)
            acc += a * (y.real if m else y.real)
            if m:
                acc += b * y.imag
    w = np.maximum(-acc, 0.0)
    peak = float(w.max())
    return w / peak if peak > 0.0 else np.zeros_like(w)


@dataclass
class MorphologyHull:
    vertices: np.ndarray
    faces: np.ndarray
    volume: float
    area: float
    sphericity: float
    elongation: float
    flatness: float
    envelope_ratio_required: float
    reached: bool
    feasible: bool
    n_vertices: int
    amplitude: float
    target: dict = field(default_factory=dict)

    def radial_function(self, directions: np.ndarray) -> np.ndarray:
        u = np.asarray(directions, dtype=float)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
        pts = np.asarray(self.vertices, dtype=float)
        hull = ConvexHull(pts)
        eq = hull.equations
        n, d = (eq[:, :3], eq[:, 3])
        dot = u @ n.T
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(
                dot > 1e-12, -d[None, :] / np.where(dot > 1e-12, dot, 1.0), np.inf
            )
        return t.min(axis=1)

    def semi_axes(self) -> np.ndarray:
        return (self.vertices.max(axis=0) - self.vertices.min(axis=0)) / 2.0


def _hull_stats(points: np.ndarray) -> tuple[ConvexHull, float, float, float]:
    hull = ConvexHull(points)
    vol = float(hull.volume)
    area = float(hull.area)
    psi = float((36.0 * np.pi * vol * vol) ** (1.0 / 3.0) / area) if area > 0 else 0.0
    return (hull, vol, area, psi)


def _normalise(
    points: np.ndarray,
    volume: float,
    elongation: float,
    flatness: float,
    *,
    iters: int = 4,
) -> np.ndarray:
    p = np.array(points, dtype=float)
    for _ in range(int(iters)):
        ext = p.max(axis=0) - p.min(axis=0)
        cur_e = float(ext[0] / ext[1])
        cur_f = float(ext[1] / ext[2])
        p = p * np.array([elongation / cur_e, flatness / cur_f, 1.0])
        vol = _hull_stats(p)[1]
        p = p * (volume / vol) ** (1.0 / 3.0)
    return p


def hull_from_morphology(
    volume: float,
    elongation: float,
    flatness: float,
    sphericity: float | None = None,
    *,
    envelope_ratio: float = 1.1,
    n_vertices: int = 26,
    seed: int = 0,
    tol: float = 0.002,
    max_iter: int = 32,
    ell_max: int = 4,
) -> MorphologyHull:
    if volume <= 0.0:
        raise ValueError("volume must be positive")
    e = max(float(elongation), 1.0)
    f = max(float(flatness), 1.0)
    semi = body_semi_axes(float(volume), e, f)
    dirs = fibonacci_directions(int(n_vertices))
    rng = np.random.default_rng(int(seed))
    w = _angularity_field(dirs, rng, ell_max=ell_max)

    def build(t: float) -> np.ndarray:
        radii = 1.0 - float(t) * w
        pts = dirs * semi[None, :] * radii[:, None]
        return _normalise(pts, float(volume), e, f)

    def measure(points: np.ndarray) -> tuple[float, float]:
        _, _, _, psi = _hull_stats(points)
        ratio = float(np.max(np.linalg.norm(points / semi[None, :], axis=1)))
        return (psi, ratio)

    lo, hi = (0.0, 0.999)
    psi_lo = measure(build(lo))[0]
    if sphericity is None or psi_lo <= float(sphericity):
        t = lo
    else:
        target = float(sphericity)
        psi_hi = measure(build(hi))[0]
        t = hi
        if psi_lo > target > psi_hi:
            for _ in range(int(max_iter)):
                mid = 0.5 * (lo + hi)
                psi = measure(build(mid))[0]
                if psi > target:
                    lo = mid
                else:
                    hi = mid
                if abs(psi - target) <= tol:
                    t = mid
                    break
            else:
                t = 0.5 * (lo + hi)
    pts = build(t)
    pts = pts - pts.mean(axis=0)
    hull, vol, area, psi = _hull_stats(pts)
    ratio = float(np.max(np.linalg.norm(pts / semi[None, :], axis=1)))
    ext = (pts.max(axis=0) - pts.min(axis=0)) / 2.0
    tri = np.asarray(hull.simplices, dtype=np.int64)
    cen = pts[tri].mean(axis=1)
    nrm = np.cross(pts[tri[:, 1]] - pts[tri[:, 0]], pts[tri[:, 2]] - pts[tri[:, 0]])
    flip = (nrm * cen).sum(axis=1) < 0.0
    tri[flip] = tri[flip][:, ::-1]
    return MorphologyHull(
        vertices=pts,
        faces=tri,
        volume=vol,
        area=area,
        sphericity=psi,
        elongation=float(ext[0] / ext[1]),
        flatness=float(ext[1] / ext[2]),
        envelope_ratio_required=ratio,
        reached=bool(
            sphericity is None or abs(psi - float(sphericity)) <= max(tol, 0.002)
        ),
        feasible=bool(
            (sphericity is None or abs(psi - float(sphericity)) <= max(tol, 0.002))
            and ratio <= float(envelope_ratio) + 1e-09
        ),
        n_vertices=int(len(pts)),
        amplitude=float(t),
        target={
            "volume": float(volume),
            "elongation": e,
            "flatness": f,
            "sphericity": None if sphericity is None else float(sphericity),
            "envelope_ratio": float(envelope_ratio),
            "n_vertices": int(n_vertices),
            "seed": int(seed),
            "semi_axes": semi.tolist(),
        },
    )


def build_hull_obstacles(
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    hulls,
    *,
    alpha: float = 1.0,
    offset_mm: float | np.ndarray = 0.0,
):
    from laguerre_core.free_domain._obstacles import ObstacleSet
    from laguerre_core.free_domain._polytope import pack_meshes

    hulls = list(hulls)
    center = np.asarray(center, dtype=float)
    semi = np.asarray(semi, dtype=float)
    if len(hulls) != len(center):
        raise ValueError(f"{len(hulls)} hulls vs {len(center)} bodies")
    per_face: list[np.ndarray] | None = None
    if (
        isinstance(offset_mm, (list, tuple))
        and len(offset_mm)
        and (np.ndim(offset_mm[0]) > 0)
    ):
        per_face = [np.asarray(x, dtype=float).reshape(-1) for x in offset_mm]
        if len(per_face) != len(hulls):
            raise ValueError(f"{len(per_face)} per-face offsets vs {len(hulls)} hulls")
        offsets = np.array([float(x.max()) if x.size else 0.0 for x in per_face])
    else:
        offsets = np.broadcast_to(np.asarray(offset_mm, dtype=float), (len(hulls),))
    if np.any(offsets < 0.0):
        raise ValueError("offset_mm must be >= 0")
    if per_face is not None or np.any(offsets > 0.0):
        from laguerre_core.free_domain._hull_bank import offset_polytope

        meshes = []
        for j, h in enumerate(hulls):
            v = np.asarray(h.vertices, dtype=float)
            f = np.asarray(h.faces, dtype=np.int64)
            t_j = float(offsets[j])
            if per_face is not None:
                v, f = offset_polytope(v, f, per_face[j])
            elif t_j > 0.0:
                v, f = offset_polytope(v, f, t_j)
            elif float(alpha) != 1.0:
                v = float(alpha) * v
            meshes.append((v / semi[j], f))
        envelope = np.array(
            [
                float(np.max(np.linalg.norm(np.asarray(m[0], dtype=float), axis=1)))
                for m in meshes
            ]
        )
    else:
        meshes = [
            (
                float(alpha) * np.asarray(h.vertices, dtype=float) / semi[j],
                np.asarray(h.faces, dtype=np.int64),
            )
            for j, h in enumerate(hulls)
        ]
        envelope = np.array(
            [float(alpha) * float(h.envelope_ratio_required) for h in hulls]
        )
    return ObstacleSet(
        center=center,
        rot=np.asarray(rot, dtype=float),
        semi=semi,
        poly_envelope=envelope,
        **pack_meshes(meshes),
    )
