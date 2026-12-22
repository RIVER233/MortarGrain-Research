from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from laguerre_core.free_domain._polytope import (
    bounding_radius,
    mesh_volume,
    point_distance,
    world_halfspaces,
    world_vertices,
)

__all__ = [
    "ObstacleSet",
    "point_ellipsoid_distance",
    "point_ellipsoid_distance_batched",
]


def point_ellipsoid_distance_batched(
    points: np.ndarray,
    centers: np.ndarray,
    rots: np.ndarray,
    semis: np.ndarray,
    n_iter: int = 60,
) -> np.ndarray:
    p = np.einsum("ij,ijk->ik", np.asarray(points, dtype=float) - centers, rots)
    semis = np.asarray(semis, dtype=float)
    a2 = semis**2
    f0 = (p * p / a2).sum(1) - 1.0
    out = np.zeros(len(p))
    m = f0 > 0.0
    if not m.any():
        return out
    q, a2m = (p[m], a2[m])
    ap2 = (semis[m] * q) ** 2

    def f(t: np.ndarray) -> np.ndarray:
        return (ap2 / (t[:, None] + a2m) ** 2).sum(1) - 1.0

    lo = np.zeros(len(q))
    hi = np.full(len(q), 1.0)
    for _ in range(60):
        grow = f(hi) > 0.0
        if not grow.any():
            break
        hi[grow] *= 2.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0.0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    t = 0.5 * (lo + hi)
    closest = a2m / (t[:, None] + a2m) * q
    out[m] = np.linalg.norm(q - closest, axis=1)
    return out


def point_ellipsoid_distance(
    points: np.ndarray,
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    n_iter: int = 60,
) -> np.ndarray:
    p = (np.asarray(points, dtype=float) - center) @ rot
    a2 = np.asarray(semi, dtype=float) ** 2
    f0 = (p * p / a2).sum(1) - 1.0
    out = np.zeros(len(p))
    m = f0 > 0.0
    if not m.any():
        return out
    q = p[m]
    ap2 = (np.asarray(semi, dtype=float) * q) ** 2

    def f(t: np.ndarray) -> np.ndarray:
        return (ap2 / (t[:, None] + a2) ** 2).sum(1) - 1.0

    lo = np.zeros(len(q))
    hi = np.full(len(q), 1.0)
    for _ in range(60):
        grow = f(hi) > 0.0
        if not grow.any():
            break
        hi[grow] *= 2.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pos = f(mid) > 0.0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    t = 0.5 * (lo + hi)
    closest = a2 / (t[:, None] + a2) * q
    out[m] = np.linalg.norm(q - closest, axis=1)
    return out


@dataclass
class ObstacleSet:
    center: np.ndarray
    rot: np.ndarray
    semi: np.ndarray
    poly_vptr: np.ndarray | None = None
    poly_verts: np.ndarray | None = None
    poly_fptr: np.ndarray | None = None
    poly_faces: np.ndarray | None = None
    poly_envelope: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.center = np.ascontiguousarray(self.center, dtype=float)
        self.rot = np.ascontiguousarray(self.rot, dtype=float)
        self.semi = np.ascontiguousarray(self.semi, dtype=float)
        if self.center.ndim != 2 or self.center.shape[1] != 3:
            raise ValueError("center must be (B, 3)")
        if self.rot.shape != (len(self.center), 3, 3):
            raise ValueError("rot must be (B, 3, 3)")
        if self.semi.shape != (len(self.center), 3):
            raise ValueError("semi must be (B, 3)")
        if np.any(self.semi <= 0.0):
            raise ValueError("semi-axes must be positive")
        self.kind = np.zeros(self.n, dtype=np.int32)
        self._wv: list[np.ndarray] = []
        self._hs: list[tuple[np.ndarray, np.ndarray]] = []
        self._slot: dict[int, int] = {}
        self._vol = 4.0 / 3.0 * np.pi * self.semi.prod(axis=1)
        if self.poly_vptr is None:
            self.poly_faces_flat = None
            self.reach_radius = self.max_semi
            self.broad_semi = self.semi
            return
        self.poly_vptr = np.ascontiguousarray(self.poly_vptr, dtype=np.int64)
        self.poly_verts = np.ascontiguousarray(self.poly_verts, dtype=float)
        self.poly_fptr = np.ascontiguousarray(self.poly_fptr, dtype=np.int64)
        faces = np.ascontiguousarray(self.poly_faces, dtype=np.int64)
        if self.poly_vptr.shape != (self.n + 1,):
            raise ValueError("poly_vptr must be (B+1,)")
        if self.poly_fptr.shape != (self.n + 1,):
            raise ValueError("poly_fptr must be (B+1,)")
        if self.poly_verts.ndim != 2 or self.poly_verts.shape[1] != 3:
            raise ValueError("poly_verts must be (P, 3)")
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("poly_faces must be (Q, 3)")
        self.poly_faces = faces
        self.poly_faces_flat = faces.reshape(-1)
        if self.poly_envelope is None:
            env = np.ones(self.n, dtype=float)
        else:
            env = np.asarray(self.poly_envelope, dtype=float).reshape(-1).copy()
            if env.shape != (self.n,):
                raise ValueError("poly_envelope must be (B,)")
        self._poly_envelope = env
        reach = self.max_semi.copy()
        for j in range(self.n):
            v0, v1 = (int(self.poly_vptr[j]), int(self.poly_vptr[j + 1]))
            if v1 <= v0:
                continue
            self.kind[j] = 1
            self._slot[j] = len(self._wv)
            fl = np.ascontiguousarray(
                faces[self.poly_fptr[j] : self.poly_fptr[j + 1]] - v0
            )
            wv = world_vertices(
                self.poly_verts[v0:v1], self.center[j], self.rot[j], self.semi[j]
            )
            self._wv.append(wv)
            self._hs.append(
                world_halfspaces(
                    self.poly_verts[v0:v1],
                    fl,
                    self.center[j],
                    self.rot[j],
                    self.semi[j],
                )
            )
            self._vol[j] = mesh_volume(wv, fl)
            reach[j] = bounding_radius(wv, self.center[j])
        self.reach_radius = reach
        self.broad_semi = self.semi * self._poly_envelope[:, None]

    @property
    def n(self) -> int:
        return int(len(self.center))

    @property
    def n_poly(self) -> int:
        return int(self.kind.sum())

    @property
    def max_semi(self) -> np.ndarray:
        return self.semi.max(axis=1)

    @property
    def min_semi(self) -> np.ndarray:
        return self.semi.min(axis=1)

    @property
    def volume(self) -> np.ndarray:
        return self._vol.copy()

    def body_mesh(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        k = self._slot.get(int(j))
        if k is None:
            raise ValueError(f"body {j} is not a polytope")
        v0 = int(self.poly_vptr[j])
        return (
            self._wv[k],
            self.poly_faces[self.poly_fptr[j] : self.poly_fptr[j + 1]] - v0,
        )

    def body_halfspaces(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        k = self._slot.get(int(j))
        if k is None:
            raise ValueError(f"body {j} is not a polytope")
        return self._hs[k]

    def distances(
        self, points: np.ndarray, j: int, *, at_least: float | None = None
    ) -> np.ndarray:
        if self.kind[j] == 0:
            return point_ellipsoid_distance(
                points, self.center[j], self.rot[j], self.semi[j]
            )
        wv, fl = self.body_mesh(j)
        n, d = self.body_halfspaces(j)
        return point_distance(points, wv, fl, n, d, at_least=at_least)

    def support(self, directions: np.ndarray) -> np.ndarray:
        u = np.asarray(directions, dtype=float)
        loc = np.einsum("...j,bji->...bi", u, self.rot)
        out = np.linalg.norm(loc * self.semi, axis=-1)
        for j in self._slot:
            uv = self.poly_verts[int(self.poly_vptr[j]) : int(self.poly_vptr[j + 1])]
            out[..., j] = np.max(
                np.einsum("...i,ki->...k", loc[..., j, :], uv * self.semi[j]), axis=-1
            )
        return out

    def sample_surface(
        self, n_per_body: int | None = None, spacing: float = 0.05, seed: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        from laguerre_core.free_domain._polytope import surface_samples

        rng = np.random.default_rng(seed)
        pts, ids = ([], [])
        for j in range(self.n):
            if self.kind[j] == 1:
                wv, fl = self.body_mesh(j)
                k = (
                    int(n_per_body)
                    if n_per_body is not None
                    else max(32, int(np.ceil(fl.shape[0] * 6)))
                )
                pj = surface_samples(
                    wv, fl, n_per_face=max(1, k // max(fl.shape[0], 1)), seed=seed + j
                )
            else:
                area = 4.0 * np.pi * np.cbrt(self.semi.prod(axis=1))[j] ** 2
                k = (
                    int(n_per_body)
                    if n_per_body is not None
                    else int(np.maximum(32, np.ceil(area / (spacing * spacing))))
                )
                u = rng.normal(size=(k, 3))
                u /= np.linalg.norm(u, axis=1, keepdims=True)
                rho = 1.0 / np.sqrt((u * u / self.semi[j] ** 2).sum(1))
                pj = u * rho[:, None] @ self.rot[j].T + self.center[j]
            pts.append(pj)
            ids.append(np.full(len(pj), j))
        return (np.vstack(pts), np.concatenate(ids))

    def candidate_pairs(
        self,
        cell_centers: np.ndarray,
        cell_radii: np.ndarray,
        margin: float = 0.0,
        exact: bool = True,
    ) -> list[np.ndarray]:
        q = np.asarray(cell_centers, dtype=float)
        rho = np.asarray(cell_radii, dtype=float) + float(margin)
        out: list[list[int]] = [[] for _ in range(len(q))]
        for j in range(self.n):
            semi_j = self.broad_semi[j] if self.kind[j] == 1 else self.semi[j]
            y = (q - self.center[j]) @ self.rot[j] / semi_j
            ny = np.linalg.norm(y, axis=1)
            near = ny <= 1.0 + rho / float(semi_j.min())
            if not near.any():
                continue
            idx = np.nonzero(near)[0]
            if exact:
                sure = (ny[idx] - 1.0) * float(semi_j.max()) <= rho[idx]
                amb_idx = idx[~sure]
                if len(amb_idx):
                    d = point_ellipsoid_distance(
                        q[amb_idx], self.center[j], self.rot[j], semi_j
                    )
                    amb_idx = amb_idx[d <= rho[amb_idx]]
                idx = np.concatenate([idx[sure], amb_idx])
            for i in idx:
                out[i].append(j)
        return [np.asarray(v, dtype=np.int64) for v in out]
