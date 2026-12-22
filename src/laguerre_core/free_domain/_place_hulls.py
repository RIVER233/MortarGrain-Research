from __future__ import annotations
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
import numpy as np
from laguerre_core.free_domain._hull import fibonacci_directions
from laguerre_core.free_domain._polytope import mesh_planes, mesh_volume
from laguerre_core.surface_texture._body_envelope import random_rotation

__all__ = [
    "HullContact",
    "HullPlacement",
    "center_bounds",
    "place_hulls",
    "min_pair_gap",
]


class HullContact:
    def __init__(
        self, meshes, *, film: float | Sequence[float] = 0.15, n_dirs: int = 162
    ) -> None:
        self.dirs = fibonacci_directions(int(n_dirs))
        _film = np.asarray(film, dtype=float)
        if _film.ndim == 0:
            self.film = float(_film)
            self.films: np.ndarray | None = None
        else:
            self.films = _film.reshape(-1)
            if len(self.films) != len(meshes):
                raise ValueError(
                    f"per-body film has {len(self.films)} entries vs {len(meshes)} meshes"
                )
            if np.any(self.films < 0.0):
                raise ValueError("per-body film must be >= 0")
            self.film = float(self.films.max())
        self.verts = [np.asarray(v, dtype=float) for v, _ in meshes]
        self.faces = [np.asarray(f, dtype=np.int64) for _, f in meshes]
        self.vdir = [
            v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)
            for v in self.verts
        ]
        self.fnorm = [
            _unique_dirs(mesh_planes(v, f)[0])
            for v, f in zip(self.verts, self.faces, strict=True)
        ]
        self.vfaces = [
            _vertex_face_normals(v, f)
            for v, f in zip(self.verts, self.faces, strict=True)
        ]
        self.vedges = [
            _vertex_edges(v, f) for v, f in zip(self.verts, self.faces, strict=True)
        ]
        self.radius = np.array(
            [float(np.linalg.norm(v, axis=1).max()) for v in self.verts]
        )
        self.volume = np.array([mesh_volume(v, f) for v, f in meshes])
        self._dense: np.ndarray | None = None
        self.centers: list[np.ndarray] = []
        self.rots: list[np.ndarray] = []
        self.body: list[int] = []
        self._hp: list[np.ndarray] = []
        self._hm: list[np.ndarray] = []

    @property
    def dense(self) -> np.ndarray:
        if self._dense is None:
            self._dense = fibonacci_directions(4096)
        return self._dense

    def film_pair(self, i: int, j: int) -> float:
        if self.films is None:
            return self.film
        return float(self.films[int(i)] + self.films[int(j)])

    def film_vec(self, k: int, bodies) -> np.ndarray:
        b = np.asarray(bodies, dtype=np.int64)
        if self.films is None:
            return np.full(len(b), self.film, dtype=float)
        return self.films[int(k)] + self.films[b]

    def clear(self) -> None:
        self.centers, self.rots, self.body = ([], [], [])
        self._hp, self._hm = ([], [])

    def commit(self, k: int, center: np.ndarray, rot: np.ndarray) -> None:
        hp, hm = self.supports(k, rot)
        self.body.append(int(k))
        self.centers.append(np.asarray(center, dtype=float))
        self.rots.append(np.asarray(rot, dtype=float))
        self._hp.append(hp)
        self._hm.append(hm)

    def rebuild(self, order, centers, rots) -> None:
        self.clear()
        for i, k in enumerate(order):
            self.commit(int(k), centers[i], rots[i])

    @property
    def n(self) -> int:
        return len(self.centers)

    def supports(self, k: int, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = self.verts[k] @ np.asarray(rot, dtype=float).T
        d = rel @ self.dirs.T
        return (d.max(axis=0), (-d).max(axis=0))

    def gaps(
        self, k: int, rot: np.ndarray, cand: np.ndarray, skip: int | None = None
    ) -> np.ndarray:
        cand = np.atleast_2d(np.asarray(cand, dtype=float))
        idx = [j for j in range(self.n) if j != skip]
        if not idx:
            return np.empty((len(cand), 0, len(self.dirs)))
        hp, _ = self.supports(k, rot)
        p = np.asarray(self.centers)[idx] @ self.dirs.T - np.stack(
            [self._hm[j] for j in idx]
        )
        q = cand @ self.dirs.T + hp[None, :]
        return p[None, :, :] - q[:, None, :]

    def contact(
        self, k: int, rot: np.ndarray, cand: np.ndarray, skip: int | None = None
    ) -> np.ndarray:
        f = self.contact_pairs(k, rot, cand, skip=skip)
        if f.shape[1] == 0:
            return np.full(len(np.atleast_2d(cand)), np.inf)
        return f.min(axis=1)

    def contact_pairs(
        self, k: int, rot: np.ndarray, cand: np.ndarray, skip: int | None = None
    ) -> np.ndarray:
        g = self.gaps(k, rot, cand, skip=skip)
        if g.shape[1] == 0:
            return np.empty((len(np.atleast_2d(cand)), 0))
        idx = [j for j in range(self.n) if j != skip]
        films = self.film_vec(k, [self.body[j] for j in idx])
        return g.max(axis=-1) / films[None, :]

    def facet_gaps(
        self,
        k: int,
        rot: np.ndarray,
        cand: np.ndarray,
        skip: int | None = None,
        chunk: int = 512,
    ) -> np.ndarray:
        cand = np.atleast_2d(np.asarray(cand, dtype=float))
        idx = [j for j in range(self.n) if j != skip]
        if not idx:
            return np.empty((len(cand), 0))
        u = self.fnorm[k] @ np.asarray(rot, dtype=float).T
        rel = self.verts[k] @ np.asarray(rot, dtype=float).T
        hk = (rel @ u.T).max(axis=0)
        hm = np.empty((len(idx), len(u)))
        for a, j in enumerate(idx):
            rh = self.verts[self.body[j]] @ self.rots[j].T
            hm[a] = (rh @ u.T).min(axis=0)
        p = np.asarray(self.centers)[idx] @ u.T + hm
        out = np.empty((len(cand), len(idx)))
        for s in range(0, len(cand), int(chunk)):
            e = min(s + int(chunk), len(cand))
            q = cand[s:e] @ u.T + hk[None, :]
            out[s:e] = (p[None, :, :] - q[:, None, :]).max(axis=-1)
        return out

    def pair_frame(
        self, i: int, ri: np.ndarray, j: int, rj: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ri = np.asarray(ri)
        rj = np.asarray(rj)
        axes = np.vstack(
            [
                self.vdir[i] @ ri.T,
                self.fnorm[i] @ ri.T,
                self.vdir[j] @ rj.T,
                self.fnorm[j] @ rj.T,
            ]
        )
        wi = self.verts[i] @ ri.T
        wj = self.verts[j] @ rj.T
        return (axes, (wi @ axes.T).max(axis=0), (-wj @ axes.T).max(axis=0))

    def pair_certificate(
        self,
        i: int,
        ri: np.ndarray,
        ci: np.ndarray,
        j: int,
        rj: np.ndarray,
        cj: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        axes, hi, hj = self.pair_frame(i, ri, j, rj)
        return _frame_gap(axes, hi, hj, np.asarray(cj) - np.asarray(ci))

    def best_pair_gap(
        self,
        i: int,
        ri: np.ndarray,
        ci: np.ndarray,
        j: int,
        rj: np.ndarray,
        cj: np.ndarray,
        *,
        dense: bool = True,
    ) -> tuple[float, np.ndarray]:
        wi = self.verts[i] @ np.asarray(ri, dtype=float).T
        wj = self.verts[j] @ np.asarray(rj, dtype=float).T
        delta = np.asarray(cj, dtype=float) - np.asarray(ci, dtype=float)
        gap, axis = self.pair_certificate(i, ri, ci, j, rj, cj)
        g = _gap_along(wi, wj, delta, self.dirs)
        m = int(np.argmax(g))
        if float(g[m]) > gap:
            gap, axis = (float(g[m]), self.dirs[m])
        if dense:
            g = _gap_along(wi, wj, delta, self.dense)
            m = int(np.argmax(g))
            if float(g[m]) > gap:
                gap, axis = (float(g[m]), self.dense[m])
        g, u = self.sat_certificate(i, ri, ci, j, rj, cj, seed_axis=axis)
        return (g, u) if g > gap else (gap, axis)

    def certified(
        self,
        i: int,
        ri: np.ndarray,
        ci: np.ndarray,
        pairs,
        *,
        tol: float = 0.0,
        exact: bool = False,
        mode: str | None = None,
    ) -> bool:
        if mode is None:
            mode = "dense" if exact else "tier2"
        for j, rj, cj in pairs:
            film_j = self.film_pair(i, j)
            gap, _ = self.pair_certificate(i, ri, ci, j, rj, cj)
            if gap < film_j - tol and mode != "tier2":
                if mode == "sat":
                    gap, _ = self.sat_certificate(i, ri, ci, j, rj, cj)
                elif mode == "dense":
                    gap, _ = self.best_pair_gap(i, ri, ci, j, rj, cj)
                else:
                    raise ValueError(f"unknown certify mode {mode!r}")
            if gap < film_j - tol:
                return False
        return True

    def sat_certificate(
        self,
        i: int,
        ri: np.ndarray,
        ci: np.ndarray,
        j: int,
        rj: np.ndarray,
        cj: np.ndarray,
        *,
        seed_axis: np.ndarray | None = None,
        iters: int = 48,
        full_pool: bool = False,
        frame: _SatFrame | None = None,
    ) -> tuple[float, np.ndarray]:
        i, j = (int(i), int(j))
        ri = np.asarray(ri, dtype=float)
        rj = np.asarray(rj, dtype=float)
        fr = frame if frame is not None else _SatFrame(self, i, ri, j, rj)
        wi, wj = (fr.wi, fr.wj)
        delta = np.asarray(cj, dtype=float) - np.asarray(ci, dtype=float)
        if seed_axis is not None:
            u0 = np.asarray(seed_axis, dtype=float)
        elif frame is not None:
            _g, _gb, u0 = fr.base_gap(delta)
        else:
            u0 = self._best_pair_axis(i, ri, ci, j, rj, cj)
        gap, u, fw_pairs = _axis_max(wi, wj, delta, u0, iters=iters)
        if full_pool:
            ei = np.vstack(self.vedges[i]) @ ri.T
            ej = np.vstack(self.vedges[j]) @ rj.T
            axes = _unit_dirs(
                np.vstack(
                    [
                        self.fnorm[i] @ ri.T,
                        self.fnorm[j] @ rj.T,
                        np.cross(ei[:, None, :], ej[None, :, :]).reshape(-1, 3),
                    ]
                )
            )
            g = _gap_along(wi, wj, delta, axes)
            m = int(np.argmax(g))
            return (float(g[m]), axes[m]) if float(g[m]) > gap else (float(gap), u)
        base = fr.base
        g_base, gb, ub = fr.base_gap(delta)
        if gb > gap:
            gap, u = (gb, ub)
        pairs: list[tuple[int, int]] = list(fw_pairs)
        for m in np.argsort(-g_base)[:8]:
            p = (int(np.argmax(wi @ base[m])), int(np.argmin(wj @ base[m])))
            if p not in pairs:
                pairs.append(p)
        for _round in range(2):
            for a, b in pairs:
                g_ab, u_ab = fr.incidence_gap(a, b, delta)
                if g_ab > gap:
                    gap, u = (g_ab, u_ab)
                    p_new = (int(np.argmax(wi @ u)), int(np.argmin(wj @ u)))
                    if p_new not in pairs:
                        pairs.append(p_new)
        return (float(gap), u)

    def _best_pair_axis(
        self,
        i: int,
        ri: np.ndarray,
        ci: np.ndarray,
        j: int,
        rj: np.ndarray,
        cj: np.ndarray,
    ) -> np.ndarray:
        u = np.vstack([self.dirs, self.fnorm[i] @ ri.T, self.fnorm[j] @ rj.T])
        wi = self.verts[i] @ ri.T
        wj = self.verts[j] @ rj.T
        g = _gap_along(
            wi, wj, np.asarray(cj, dtype=float) - np.asarray(ci, dtype=float), u
        )
        return u[int(np.argmax(g))]

    def worst_axis(
        self, k: int, rot: np.ndarray, c: np.ndarray, skip: int | None = None
    ) -> tuple[int, int, float]:
        idx = [j for j in range(self.n) if j != skip]
        g = self.gaps(k, rot, c, skip=skip)[0]
        j, m = np.unravel_index(int(np.argmin(g)), g.shape)
        return (idx[int(j)], int(m), float(g[j, m]))


def _unique_dirs(normals: np.ndarray, decimals: int = 5) -> np.ndarray:
    key = np.round(np.asarray(normals, dtype=float), int(decimals))
    _, idx = np.unique(key, axis=0, return_index=True)
    return np.asarray(normals, dtype=float)[np.sort(idx)]


def _mesh_edges(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v, f = (np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64))
    return np.vstack(
        [v[f[:, 0]] - v[f[:, 1]], v[f[:, 1]] - v[f[:, 2]], v[f[:, 2]] - v[f[:, 0]]]
    )


def _vertex_edges(verts: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    v, f = (np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64))
    pairs = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    pairs = np.vstack([pairs, pairs[:, ::-1]])
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    keep = np.ones(len(pairs), dtype=bool)
    keep[1:] = np.any(pairs[1:] != pairs[:-1], axis=1)
    pairs = pairs[keep]
    cut = np.searchsorted(pairs[:, 0], np.arange(len(v) + 1))
    return [v[pairs[cut[a] : cut[a + 1], 1]] - v[a] for a in range(len(v))]


def _vertex_face_normals(verts: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    v, f = (np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64))
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    out: list[list[np.ndarray]] = [[] for _ in range(len(v))]
    for t in range(len(f)):
        for a in f[t]:
            out[int(a)].append(n[t])
    return [_unit_dirs(np.asarray(o)) if o else np.zeros((0, 3)) for o in out]


class _SatFrame:
    __slots__ = (
        "contact",
        "i",
        "ri",
        "j",
        "rj",
        "wi",
        "wj",
        "base",
        "hi_base",
        "lo_base",
        "_inc",
    )

    def __init__(self, contact, i: int, ri: np.ndarray, j: int, rj: np.ndarray) -> None:
        self.contact = contact
        self.i, self.j = (int(i), int(j))
        self.ri = np.asarray(ri, dtype=float)
        self.rj = np.asarray(rj, dtype=float)
        self.wi = contact.verts[self.i] @ self.ri.T
        self.wj = contact.verts[self.j] @ self.rj.T
        self.base = np.vstack(
            [
                contact.dirs,
                contact.fnorm[self.i] @ self.ri.T,
                contact.fnorm[self.j] @ self.rj.T,
            ]
        )
        self.hi_base = (self.wi @ self.base.T).max(axis=0)
        self.lo_base = (self.wj @ self.base.T).min(axis=0)
        self._inc: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def base_gap(self, delta: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        g = self.base @ delta + self.lo_base - self.hi_base
        m = int(np.argmax(g))
        return (g, float(g[m]), self.base[m])

    def incidence(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (int(a), int(b))
        hit = self._inc.get(key)
        if hit is None:
            c = self.contact
            axes = _unit_dirs(
                np.vstack(
                    [
                        c.vfaces[self.i][key[0]] @ self.ri.T,
                        c.vfaces[self.j][key[1]] @ self.rj.T,
                        np.cross(
                            (c.vedges[self.i][key[0]] @ self.ri.T)[:, None, :],
                            (c.vedges[self.j][key[1]] @ self.rj.T)[None, :, :],
                        ).reshape(-1, 3),
                    ]
                )
            )
            hit = (axes, (self.wi @ axes.T).max(axis=0), (self.wj @ axes.T).min(axis=0))
            self._inc[key] = hit
        return hit

    def incidence_gap(
        self, a: int, b: int, delta: np.ndarray
    ) -> tuple[float, np.ndarray | None]:
        axes, hi, lo = self.incidence(a, b)
        if not len(axes):
            return (-np.inf, None)
        g = axes @ delta + lo - hi
        m = int(np.argmax(g))
        return (float(g[m]), axes[m])


def _frame_gap(
    axes: np.ndarray, hi: np.ndarray, hj: np.ndarray, delta: np.ndarray
) -> tuple[float, np.ndarray]:
    g = axes @ delta - hi - hj
    m = int(np.argmax(g))
    return (float(g[m]), axes[m])


def _gap_along(
    wi: np.ndarray, wj: np.ndarray, delta: np.ndarray, axes: np.ndarray
) -> np.ndarray:
    u = np.atleast_2d(np.asarray(axes, dtype=float))
    return u @ delta + (wj @ u.T).min(axis=0) - (wi @ u.T).max(axis=0)


def _axis_max(
    wi: np.ndarray,
    wj: np.ndarray,
    delta: np.ndarray,
    u0: np.ndarray,
    *,
    iters: int = 48,
    tol: float = 1e-12,
) -> tuple[float, np.ndarray, list[tuple[int, int]]]:
    u = np.asarray(u0, dtype=float)
    nu = float(np.linalg.norm(u))
    u = u / nu if nu > 1e-300 else np.array([0.0, 0.0, 1.0])
    best_gap = -np.inf
    best_u = u.copy()
    pairs: list[tuple[int, int]] = []
    for k in range(int(iters)):
        da = wi @ u
        db = wj @ u
        a, b = (int(np.argmax(da)), int(np.argmin(db)))
        if (a, b) not in pairs:
            pairs.append((a, b))
        g = _gap_along(wi, wj, delta, u[None, :])[0]
        if g > best_gap:
            best_gap, best_u = (float(g), u.copy())
        gr = delta + wj[b] - wi[a]
        ng = float(np.linalg.norm(gr))
        if ng <= tol:
            break
        u = (1.0 - 2.0 / (k + 2.0)) * u + 2.0 / (k + 2.0) * (gr / ng)
        nu = float(np.linalg.norm(u))
        if nu <= 1e-12:
            break
        u = u / nu
        if float(gr @ u) >= ng - tol * max(1.0, ng):
            break
    return (best_gap, best_u, pairs)


def _unit_dirs(a: np.ndarray, decimals: int = 5) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 3)
    nrm = np.linalg.norm(a, axis=1)
    a = a[nrm > 1e-09] / nrm[nrm > 1e-09, None]
    flip = a[:, 0] < 0.0
    tie = (a[:, 0] == 0.0) & (a[:, 1] < 0.0)
    flip |= tie
    a[flip] *= -1.0
    key = np.round(a, int(decimals))
    _, idx = np.unique(key, axis=0, return_index=True)
    return a[np.sort(idx)]


@dataclass
class HullPlacement:
    centers: np.ndarray
    rot: np.ndarray
    order: np.ndarray
    volume: np.ndarray
    failed: list[int] = field(default_factory=list)
    wall_s: float = 0.0
    n_batches: int = 0
    min_pair_f: float = float("inf")
    min_pair_gap: float = float("inf")
    restarts_used: int = 1
    n_repaired: int = 0
    n_reorient: int = 0
    n_dirs: int = 0
    phase_volume_fraction: float = 0.0
    box_mode: str = "bound_sphere"

    @property
    def n(self) -> int:
        return len(self.centers)

    def is_strict(self) -> bool:
        return not self.failed and self.min_pair_f >= 1.0


def min_pair_gap(
    contact: HullContact, *, exact: bool = True, sat: bool = False
) -> tuple[float, float]:
    if contact.n < 2:
        return (float("inf"), float("inf"))
    worst = np.inf
    worst_f = np.inf
    for i in range(contact.n):
        for j in range(i + 1, contact.n):
            bi, bj = (contact.body[i], contact.body[j])
            film_ij = contact.film_pair(bi, bj)
            if exact or sat:
                ri, ci = (contact.rots[i], contact.centers[i])
                rj, cj = (contact.rots[j], contact.centers[j])
                gap, _ = contact.pair_certificate(bi, ri, ci, bj, rj, cj)
                if gap < film_ij or sat:
                    gap, _ = contact.best_pair_gap(bi, ri, ci, bj, rj, cj, dense=sat)
            else:
                g = contact.gaps(
                    contact.body[i], contact.rots[i], contact.centers[i], skip=None
                )
                sl = [q for q in range(contact.n) if q != i]
                g = g[:, [sl.index(j)], :]
                gap = float(g.max(axis=-1).min())
            worst = min(worst, gap)
            if film_ij > 0.0:
                worst_f = min(worst_f, float(gap) / film_ij)
    return (worst, worst_f)


def center_bounds(
    contact: HullContact,
    k: int,
    rot: np.ndarray,
    box: float,
    box_mode: str = "bound_sphere",
) -> tuple[np.ndarray, np.ndarray]:
    if str(box_mode) == "bound_sphere":
        r = float(contact.radius[k])
        return (np.full(3, r), np.full(3, box - r))
    if str(box_mode) != "solid":
        raise ValueError(
            f"unknown box_mode {box_mode!r} (use 'bound_sphere' or 'solid')"
        )
    rel = contact.verts[k] @ np.asarray(rot, dtype=float).T
    lo = -rel.min(axis=0)
    hi = np.maximum(box - rel.max(axis=0), lo)
    return (lo, hi)


def _fits_box(
    contact: HullContact,
    k: int,
    rot: np.ndarray,
    c: np.ndarray,
    box: float,
    box_mode: str,
) -> bool:
    lo, hi = center_bounds(contact, k, rot, box, box_mode)
    cc = np.asarray(c, dtype=float)
    return bool(np.all(cc >= lo - 1e-12) and np.all(cc <= hi + 1e-12))


def _repair(
    contact: HullContact,
    k: int,
    rot: np.ndarray,
    c: np.ndarray,
    box: float,
    *,
    max_iter: int = 60,
    step_gain: float = 1.02,
    exact: bool = False,
    mode: str | None = None,
    box_mode: str = "bound_sphere",
) -> np.ndarray | None:
    lo_b, hi_b = center_bounds(contact, k, rot, box, box_mode)
    c = np.clip(np.asarray(c, dtype=float), lo_b, hi_b)
    if contact.n == 0:
        return c
    if mode is None:
        mode = "dense" if exact else None
    t2 = [
        contact.pair_frame(k, rot, contact.body[j], contact.rots[j])
        for j in range(contact.n)
    ]
    sat = (
        [
            _SatFrame(contact, k, rot, contact.body[j], contact.rots[j])
            for j in range(contact.n)
        ]
        if mode == "sat"
        else None
    )
    for _ in range(int(max_iter)):
        worst = (np.inf, None)
        for j in range(contact.n):
            film_j = contact.film_pair(k, contact.body[j])
            axes, hi, hj = t2[j]
            cj = contact.centers[j]
            gap, axis = _frame_gap(axes, hi, hj, cj - c)
            if mode is not None and mode != "tier2" and (gap < film_j):
                if sat is not None:
                    gap2, axis2 = contact.sat_certificate(
                        k, rot, c, contact.body[j], contact.rots[j], cj, frame=sat[j]
                    )
                else:
                    gap2, axis2 = contact.best_pair_gap(
                        k, rot, c, contact.body[j], contact.rots[j], cj
                    )
                if gap2 > gap:
                    gap, axis = (gap2, axis2)
            if gap - film_j < worst[0]:
                worst = (gap - film_j, axis)
        deficit, u = worst
        if deficit >= 0.0:
            return c
        need = -deficit * step_gain
        c_new = np.clip(c + need * u, lo_b, hi_b)
        if float(np.linalg.norm(c_new - c)) < 1e-12:
            blocked = (c <= lo_b + 1e-12) & (u < 0.0) | (c >= hi_b - 1e-12) & (u > 0.0)
            up = np.where(blocked, 0.0, u)
            if not np.any(up):
                return None
            c_new = np.clip(c + need * up, lo_b, hi_b)
            if float(np.linalg.norm(c_new - c)) < 1e-12:
                return None
        c = c_new
    return None


def _best_orientation(
    contact: HullContact,
    k: int,
    c: np.ndarray,
    n_try: int,
    rng: np.random.Generator,
    r0: np.ndarray,
    skip: int | None = None,
) -> tuple[np.ndarray, float]:
    if contact.n <= (1 if skip is not None else 0):
        return (r0, float("inf"))

    def score(rot: np.ndarray) -> float:
        return float(contact.contact(k, rot, c, skip=skip)[0])

    best, best_s = (r0, score(r0))
    for _ in range(max(0, int(n_try) - 1)):
        rot = random_rotation(int(rng.integers(0, 2**31)))
        s = score(rot)
        if s > best_s:
            best, best_s = (rot, s)
    return (best, best_s)


def place_hulls(
    meshes,
    box: float,
    film: float | Sequence[float] = 0.15,
    *,
    seed: int = 2026,
    n_dirs: int = 162,
    batch: int = 4096,
    chunk: int = 512,
    max_batches: int = 200,
    restarts: int = 3,
    n_orient: int = 12,
    top_k: int = 12,
    n_probe: int = 0,
    n_repair_probe: int = 8,
    orient_tries: int = 1,
    use_facets: bool = False,
    touch_frac: float = 0.0,
    refine: bool = True,
    exact_cert: bool = False,
    cert_mode: str | None = None,
    repair_mode: str | None = None,
    box_mode: str = "bound_sphere",
    verbose: bool = True,
) -> HullPlacement:
    t0 = time.time()
    meshes = [
        (np.asarray(v, dtype=float), np.asarray(f, dtype=np.int64)) for v, f in meshes
    ]
    contact = HullContact(meshes, film=film, n_dirs=n_dirs)
    order = np.argsort(-contact.volume)
    best: tuple | None = None
    restarts_used = 0
    for k_restart in range(max(1, int(restarts))):
        restarts_used = k_restart + 1
        rng = np.random.default_rng(int(seed) + 7919 * k_restart)
        contact.clear()
        placed_order: list[int] = []
        failed: list[int] = []
        n_batches = n_repaired = 0
        for k in order:
            r = float(contact.radius[k])
            c = None
            rot_ok = random_rotation(int(rng.integers(0, 2**31)))
            n_tries = max(1, int(orient_tries))
            batches_per_try = max(1, int(max_batches) // n_tries)
            for _try in range(n_tries):
                rot_try = (
                    rot_ok
                    if _try == 0
                    else random_rotation(int(rng.integers(0, 2**31)))
                )
                lo_b, hi_b = center_bounds(contact, k, rot_try, box, box_mode)
                for _ in range(batches_per_try):
                    n_batches += 1
                    cand = (
                        rng.random((int(batch), 3)) * (box - 2 * r) + r
                        if box_mode == "bound_sphere"
                        else rng.random((int(batch), 3)) * (hi_b - lo_b) + lo_b
                    )
                    if touch_frac > 0.0 and contact.n:
                        n_t = int(
                            min(len(cand), max(1, round(float(touch_frac) * len(cand))))
                        )
                        j = rng.integers(0, contact.n, n_t)
                        d = rng.normal(size=(n_t, 3))
                        d /= np.maximum(
                            np.linalg.norm(d, axis=1, keepdims=True), 1e-300
                        )
                        rel_k = contact.verts[k] @ np.asarray(rot_try, dtype=float).T
                        hi = -(rel_k @ d.T).min(axis=0)
                        hj = np.empty(n_t)
                        bodies_j = np.asarray(contact.body)[j]
                        for a in range(n_t):
                            rel_j = contact.verts[bodies_j[a]] @ contact.rots[j[a]].T
                            hj[a] = (rel_j @ d[a]).max()
                        gap = hi + hj + contact.film_vec(k, bodies_j)
                        cand[:n_t] = np.clip(
                            np.asarray(contact.centers)[j] + d * gap[:, None],
                            lo_b,
                            hi_b,
                        )
                    f_ij = contact.contact_pairs(k, rot_try, cand)
                    f_min = (
                        f_ij.min(axis=1)
                        if f_ij.shape[1]
                        else np.full(len(cand), np.inf)
                    )
                    films_all = contact.film_vec(k, contact.body)
                    f_facet = (
                        contact.facet_gaps(k, rot_try, cand) / films_all[None, :]
                        if use_facets and contact.n
                        else None
                    )
                    if f_facet is not None and f_facet.shape[1]:
                        f_score = np.maximum(f_min, f_facet.min(axis=1))
                    else:
                        f_score = f_min
                    good = np.flatnonzero(f_score >= 1.0)
                    if len(good):
                        c = cand[int(good[0])]
                        break
                    order_c = np.argsort(-f_score)[: max(1, int(top_k))]
                    if n_probe and len(cand) > len(order_c):
                        extra = rng.choice(
                            len(cand), size=min(int(n_probe), len(cand)), replace=False
                        )
                        order_c = np.concatenate([order_c, extra])
                    hit = None
                    for ci in order_c:
                        near = sorted(
                            (
                                j
                                for j in range(contact.n)
                                if min(
                                    f_ij[ci, j],
                                    f_facet[ci, j]
                                    if f_facet is not None and f_facet.shape[1]
                                    else f_ij[ci, j],
                                )
                                < 1.0
                            ),
                            key=lambda j: min(
                                f_ij[ci, j],
                                f_facet[ci, j]
                                if f_facet is not None and f_facet.shape[1]
                                else f_ij[ci, j],
                            ),
                        )
                        if contact.certified(
                            k,
                            rot_try,
                            cand[ci],
                            [
                                (contact.body[j], contact.rots[j], contact.centers[j])
                                for j in near
                            ],
                            tol=1e-09,
                            exact=exact_cert,
                            mode=cert_mode,
                        ):
                            hit = int(ci)
                            break
                    if hit is not None:
                        c = cand[hit]
                        break
                    seed_idx = list(np.argsort(-f_score)[: max(1, int(top_k))])
                    if len(cand) > len(seed_idx):
                        seed_idx += list(
                            rng.choice(
                                len(cand),
                                size=min(int(n_repair_probe), len(cand)),
                                replace=False,
                            )
                        )
                    for ci in seed_idx:
                        c_rep = _repair(
                            contact,
                            k,
                            rot_try,
                            cand[int(ci)],
                            box,
                            mode=repair_mode,
                            exact=exact_cert,
                            box_mode=box_mode,
                        )
                        if c_rep is not None:
                            c, n_repaired = (c_rep, n_repaired + 1)
                            break
                    if c is not None:
                        break
                if c is not None:
                    rot_ok = rot_try
                    break
            if c is None:
                failed.append(int(k))
                if verbose:
                    print(
                        f"  [hulls] body {int(k)} FAILED after {max_batches} batches",
                        flush=True,
                    )
                continue
            if contact.n:
                rot_best, f_best = _best_orientation(
                    contact, k, c, int(n_orient), rng, rot_ok
                )
                if f_best >= 1.0 and _fits_box(contact, k, rot_best, c, box, box_mode):
                    rot_ok = rot_best
                else:
                    c_rep = _repair(
                        contact,
                        k,
                        rot_best,
                        c,
                        box,
                        mode=repair_mode,
                        exact=exact_cert,
                        box_mode=box_mode,
                    )
                    if c_rep is not None:
                        c, rot_ok = (c_rep, rot_best)
                        n_repaired += 1
            contact.commit(int(k), c, rot_ok)
            placed_order.append(int(k))
            if verbose and len(placed_order) % max(1, len(meshes) // 10) == 0:
                print(
                    f"  [hulls] {len(placed_order)}/{len(meshes)} placed, {time.time() - t0:.0f}s, {len(failed)} stranded",
                    flush=True,
                )
        gap, f_worst = min_pair_gap(contact, sat=exact_cert)
        score = (len(failed), -gap)
        out = HullPlacement(
            centers=np.asarray(contact.centers, dtype=float),
            rot=np.asarray(contact.rots, dtype=float),
            order=np.asarray(placed_order, dtype=np.int64),
            volume=contact.volume[np.asarray(placed_order, dtype=np.int64)]
            if placed_order
            else np.zeros(0),
            failed=failed,
            wall_s=time.time() - t0,
            n_batches=n_batches,
            min_pair_f=f_worst,
            min_pair_gap=gap,
            restarts_used=restarts_used,
            n_repaired=n_repaired,
            n_dirs=int(n_dirs),
            phase_volume_fraction=float(contact.volume.sum() / box**3),
            box_mode=str(box_mode),
        )
        if best is None or score < best[0]:
            best = (score, out)
        if not failed:
            break
    assert best is not None
    out = best[1]
    if refine and out.n > 1:
        out = refine_orientations(
            meshes,
            out,
            box=box,
            film=film,
            n_dirs=n_dirs,
            seed=seed,
            n_try=max(2, int(n_orient)),
            strong_report=exact_cert,
            box_mode=box_mode,
        )
    if verbose:
        print(
            f"  [hulls] {out.n}/{len(meshes)} polytopes in {out.wall_s:.1f}s (phi={out.phase_volume_fraction:.3f}, min gap {out.min_pair_gap:.4f} mm, min F {out.min_pair_f:.4f}, repaired {out.n_repaired}, re-aimed {out.n_reorient}, restarts {out.restarts_used})",
            flush=True,
        )
    return out


def refine_orientations(
    meshes,
    placement: HullPlacement,
    *,
    box: float,
    film: float | Sequence[float],
    n_dirs: int,
    seed: int,
    n_try: int = 12,
    strong_report: bool = False,
    box_mode: str = "bound_sphere",
) -> HullPlacement:
    order = [int(k) for k in placement.order]
    centers = np.asarray(placement.centers, dtype=float)
    rots = [np.asarray(r, dtype=float) for r in placement.rot]
    contact = HullContact(meshes, film=film, n_dirs=n_dirs)
    contact.rebuild(order, centers, rots)
    rng = np.random.default_rng(int(seed) + 104729)
    n_reorient = 0
    for i in range(len(order)):
        k = order[i]
        c = centers[i]
        rot_best, best_s = (rots[i], _score(contact, k, c, rots[i], skip=i))
        for _ in range(max(0, int(n_try) - 1)):
            rot = random_rotation(int(rng.integers(0, 2**31)))
            s = _score(contact, k, c, rot, skip=i)
            if s > best_s:
                rot_best, best_s = (rot, s)
        if (
            best_s >= 1.0
            and (not np.array_equal(rot_best, rots[i]))
            and _fits_box(contact, k, rot_best, c, box, box_mode)
        ):
            rots[i] = rot_best
            n_reorient += 1
            contact.rots[i] = rot_best
            contact._hp[i], contact._hm[i] = contact.supports(k, rot_best)
    gap, f_worst = min_pair_gap(contact, sat=strong_report)
    placement.rot = np.asarray(rots, dtype=float)
    placement.min_pair_gap = gap
    placement.min_pair_f = f_worst
    placement.n_reorient = n_reorient
    return placement


def _score(
    contact: HullContact,
    k: int,
    c: np.ndarray,
    rot: np.ndarray,
    skip: int | None = None,
) -> float:
    if contact.n <= (1 if skip is not None else 0):
        return float("inf")
    return float(contact.contact(k, rot, c, skip=skip)[0])
