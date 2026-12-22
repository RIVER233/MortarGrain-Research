from __future__ import annotations
import multiprocessing as mp
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
import numpy as np
from laguerre_core.free_domain._carve import CarveTexture
from laguerre_core.free_domain._polytope import radial_function
from laguerre_core.free_domain._room_place import best_placement, rotation_bank
from laguerre_core.surface_texture._body_envelope import body_semi_axes

_R4_ESCAPE_FACES: int = 6
_R4_VERTEX_FACES: bool = True
_R4_ESCAPE_MULTI: int = 3
_R4_ESCAPE_CAP: int = 512
REFUSE_REASONS = (
    "",
    "room_plate",
    "cell_shape_short",
    "lp_infeasible",
    "omega_uncert",
    "room_empty",
    "geometry_short",
)
REFUSE_REASON_ALIASES = {"volume_short": "cell_shape_short"}
CARVE_BASE_ALIASES: dict[str, str] = {"cell_affine_bilateral": "in_cell"}


def canonical_carve_base(name: str) -> str:
    return CARVE_BASE_ALIASES.get(str(name), str(name))


FALLBACK_REASONS = ("cell_shape_short", "room_plate", "room_empty")
FALLBACK_DEFAULT: bool = True
FALLBACK_CELL_SOURCE: bool = True
__all__ = [
    "REFUSE_REASONS",
    "REFUSE_REASON_ALIASES",
    "FineDelivery",
    "build_rooms",
    "cell_form_ratios",
    "cell_matched_form",
    "attach_omega_constraints",
    "clip_cell_by_halfspaces",
    "obstacle_entry_radial",
    "unique_halfspaces",
    "polytope_centroid",
    "FineRooms",
    "room_free_volumes",
    "RoomStarvedError",
    "starved_fraction",
    "enforce_cells_not_starved",
    "carve_in_cell",
    "cell_frame",
    "deliver_fine",
    "shape_mapped_base",
    "shape_inscribed_base",
    "synthetic_base",
    "ellipsoid_radial",
    "rooms_from_vertices",
    "star_volumes",
    "star_volume_centroid",
    "refine_room_anchor",
    "improve_omega_anchors",
    "escape_planes",
    "best_escape_planes",
    "convex_piece_radial",
    "piece_ratio",
    "fallback_body_from_room",
    "fallback_body_from_cell",
    "vertex_scaled_free_body",
    "cell_star_radial",
]
CONTAINMENT_TOL_MM = 1e-06
MATERIAL_VOLUME_REL_TOL = 1e-08


def unique_halfspaces(
    normals: np.ndarray, offsets: np.ndarray, tol: float = 1e-09
) -> tuple[np.ndarray, np.ndarray]:
    key = np.round(
        np.hstack([np.asarray(normals, float), np.asarray(offsets, float)[:, None]]), 9
    )
    _, first = np.unique(key, axis=0, return_index=True)
    sel = np.sort(first)
    return (np.asarray(normals, float)[sel], np.asarray(offsets, float)[sel])


@dataclass
class FineRooms:
    verts: np.ndarray
    vptr: np.ndarray
    centroid: np.ndarray
    volume: np.ndarray
    thin_ratio: np.ndarray
    seed: np.ndarray | None = None
    obs_n: list | None = None
    obs_d: list | None = None
    obs_groups: list | None = None
    obs_bad_anchor: np.ndarray | None = None
    _hull: list = field(default_factory=list, repr=False)

    @property
    def n_cell(self) -> int:
        return len(self.vptr) - 1

    def hull(self, cell: int):
        if len(self._hull) < self.n_cell:
            self._hull.extend([None] * (self.n_cell - len(self._hull)))
        got = self._hull[cell]
        if got is None:
            from scipy.spatial import ConvexHull

            verts = self.verts[self.vptr[cell] : self.vptr[cell + 1]]
            if len(verts) < 4:
                raise ValueError(f"cell {cell} has only {len(verts)} vertices; no room")
            hull = ConvexHull(verts)
            _n, _d = unique_halfspaces(hull.equations[:, :3], -hull.equations[:, 3])
            got = (verts, np.asarray(hull.simplices, np.int64), _n, _d)
            self._hull[cell] = got
        return got

    def radial(
        self, cell: int, dirs: np.ndarray, origin: np.ndarray | None = None
    ) -> np.ndarray:
        _, _, normals, offsets = self.hull(cell)
        o = self.centroid[cell] if origin is None else np.asarray(origin, float)
        dot = dirs @ normals.T
        ok = dot > 1e-12
        t = np.where(
            ok, (offsets - normals @ o)[None, :] / np.where(ok, dot, 1.0), np.inf
        )
        r = t.min(axis=1)
        if self.obs_groups is not None and self.obs_groups[cell] is not None:
            if self.obs_bad_anchor is not None and self.obs_bad_anchor[cell]:
                return np.zeros_like(r)
            r_obs = self.obstacle_radial(cell, dirs, o)
            if r_obs is not None:
                r = np.minimum(r, r_obs)
        return r

    def obstacle_radial(
        self, cell: int, dirs: np.ndarray, origin: np.ndarray | None = None
    ) -> np.ndarray | None:
        groups = self.obs_groups[cell] if self.obs_groups is not None else None
        if groups is None:
            return None
        o = self.centroid[cell] if origin is None else np.asarray(origin, float)
        out = np.full(len(np.asarray(dirs)), np.inf)
        for nj, dj, _wv in groups:
            np.minimum(out, obstacle_entry_radial(dirs, o, nj, dj), out=out)
        return out

    def omega_scale_cap(
        self,
        cell: int,
        radii: np.ndarray,
        dirs: np.ndarray,
        origin: np.ndarray | None = None,
    ) -> float:
        r_obs = self.obstacle_radial(cell, dirs, origin)
        if r_obs is None:
            return np.inf
        r = np.asarray(radii, float)
        ok = np.isfinite(r_obs) & (r > 1e-12)
        if not ok.any():
            return np.inf
        return float(np.min(r_obs[ok] / r[ok]))


def _rooms_cache_fingerprint(pts: np.ndarray, weights: np.ndarray) -> str:
    import hashlib

    h = hashlib.sha256()
    for tag, arr in (("points", pts), ("weights", weights)):
        a = np.ascontiguousarray(np.asarray(arr, float))
        h.update(tag.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:32]


def build_rooms(
    points: np.ndarray,
    weights: np.ndarray,
    *,
    cache: str | None = None,
    box: float | None = None,
    obstacles=None,
    log: Callable[[str], None] | None = None,
    starve_tol: float = 0.01,
) -> FineRooms:
    from pathlib import Path

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    pts = np.asarray(points, float)
    n = len(pts)
    fp = _rooms_cache_fingerprint(pts, weights)
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        n_ok = len(z["vptr"]) - 1 == n
        has_fp = "_fp" in z.files
        same_inputs = not has_fp or str(np.asarray(z["_fp"]).reshape(-1)[0]) == fp
        if n_ok and same_inputs:
            _log(
                f"rooms: reuse {cache}"
                + ("" if has_fp else " (no fingerprint; count only)")
            )
            rooms = _rooms_from_arrays(
                z["verts"], z["vptr"], z["centroid"], z["volume"], seed=pts
            )
            return (
                rooms
                if obstacles is None
                else attach_omega_constraints(rooms, obstacles, log=log)
            )
        if n_ok and (not same_inputs):
            _log(
                f"rooms: cache {cache} fingerprint mismatch ⇒ **refuse reuse**, recompute"
            )
    from laguerre_core.tessellation.tessellation_backend import run_geogram_tessellation

    lim = float(box) if box is not None else float(pts.max()) + 1e-09
    cells = run_geogram_tessellation(
        points=pts,
        weights=np.asarray(weights, float),
        domain_spec={"type": "box", "limits": np.array([[0.0, lim]] * 3)},
        logger=None,
    )
    verts_list: list[np.ndarray | None] = [None] * n
    cent = np.zeros((n, 3))
    vol = np.zeros(n)
    for c in cells:
        i = int(c.id)
        v = np.asarray(c.vertices, float)
        _, first = np.unique(v, axis=0, return_index=True)
        verts_list[i] = v[np.sort(first)]
        cent[i] = np.asarray(c.centroid, float)
        vol[i] = float(c.volume)
    if any((v is None for v in verts_list)):
        n_missing = sum((v is None for v in verts_list))
        frac = n_missing / max(n, 1)
        if frac > float(starve_tol):
            raise ValueError(
                f"{n_missing} cells lack verts {frac:.4%}>{float(starve_tol):.4%}"
            )
        keep = [i for i, v in enumerate(verts_list) if v is not None]
        _log(
            f"rooms: {n_missing} lack vertices ({frac:.4%} ≤ tol {float(starve_tol):.4%}) ⇒ **dropped explicitly**, keeping {len(keep)}/{n} rooms (not silent)"
        )
        for i in range(n):
            if verts_list[i] is None:
                cent[i] = np.nan
                vol[i] = 0.0
    nv = np.array([0 if v is None else len(v) for v in verts_list], np.int64)
    vptr = np.zeros(n + 1, np.int64)
    vptr[1:] = np.cumsum(nv)
    _nonnull = [v for v in verts_list if v is not None]
    verts = np.concatenate(_nonnull, axis=0) if _nonnull else np.zeros((0, 3), float)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache, verts=verts, vptr=vptr, centroid=cent, volume=vol, _fp=np.asarray(fp)
        )
        _log(f"rooms: wrote {cache}")
    rooms = _rooms_from_arrays(verts, vptr, cent, vol, seed=pts)
    return (
        rooms
        if obstacles is None
        else attach_omega_constraints(rooms, obstacles, log=log)
    )


def rooms_from_vertices(cells: list[np.ndarray]) -> FineRooms:
    verts = np.concatenate([np.asarray(c, float) for c in cells], axis=0)
    nv = np.array([len(c) for c in cells], np.int64)
    vptr = np.zeros(len(cells) + 1, np.int64)
    vptr[1:] = np.cumsum(nv)
    cent = np.stack([np.asarray(c, float).mean(axis=0) for c in cells])
    from scipy.spatial import ConvexHull

    vol = np.array([float(ConvexHull(np.asarray(c, float)).volume) for c in cells])
    return _rooms_from_arrays(verts, vptr, cent, vol, seed=cent)


def _rooms_from_arrays(
    verts: np.ndarray,
    vptr: np.ndarray,
    centroid: np.ndarray,
    volume: np.ndarray,
    seed: np.ndarray | None = None,
) -> FineRooms:
    from laguerre_core.free_domain._clip import thin_ratio_from_verts

    n_cell = len(vptr) - 1
    thin = thin_ratio_from_verts(vptr, verts, n_cell)
    return FineRooms(
        verts=np.asarray(verts, float),
        vptr=np.asarray(vptr, np.int64),
        centroid=np.asarray(centroid, float),
        volume=np.asarray(volume, float),
        thin_ratio=thin,
        seed=None if seed is None else np.asarray(seed, float),
    )


def polytope_centroid(verts: np.ndarray) -> tuple[np.ndarray, float]:
    from scipy.spatial import ConvexHull

    vv = np.asarray(verts, float)
    h = ConvexHull(vv)
    f = np.asarray(h.simplices, np.int64).copy()
    nrm = np.asarray(h.equations[:, :3], float)
    for i in range(len(f)):
        a, b, c = (vv[f[i, 0]], vv[f[i, 1]], vv[f[i, 2]])
        if float(nrm[i] @ np.cross(b - a, c - a)) < 0.0:
            f[i] = f[i][[0, 2, 1]]
    v0, v1, v2 = (vv[f[:, 0]], vv[f[:, 1]], vv[f[:, 2]])
    tet = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    vol = float(tet.sum())
    if vol <= 0.0:
        return (vv.mean(axis=0), 0.0)
    return ((tet[:, None] * (v0 + v1 + v2) / 4.0).sum(axis=0) / vol, vol)


def clip_cell_by_halfspaces(
    cell_verts: np.ndarray, extra_n: np.ndarray, extra_d: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray, float]:
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    vv = np.asarray(cell_verts, float)
    h = ConvexHull(vv)
    nrm_all = np.vstack(
        [np.asarray(h.equations[:, :3], float), np.asarray(extra_n, float)]
    )
    off_all = np.concatenate(
        [-np.asarray(h.equations[:, 3], float), np.asarray(extra_d, float)]
    )
    res = linprog(
        c=[0.0, 0.0, 0.0, -1.0],
        A_ub=np.hstack([nrm_all, np.ones((len(nrm_all), 1))]),
        b_ub=off_all,
        bounds=[(None, None)] * 4,
        method="highs",
    )
    if res.status != 0 or not np.isfinite(res.x[3]) or res.x[3] <= 1e-09:
        return (None, res.x[:3] if res.status == 0 else vv.mean(axis=0), 0.0)
    x0 = np.asarray(res.x[:3], float)
    hs = np.hstack([nrm_all, (-off_all)[:, None]])
    try:
        inter = np.asarray(HalfspaceIntersection(hs, x0).intersections, float)
    except Exception:
        return (None, x0, 0.0)
    if len(inter) < 4:
        return (None, x0, 0.0)
    inside = (inter @ nrm_all.T - off_all).max(axis=1) <= 1e-09
    inter = inter[inside]
    if len(inter) < 4:
        return (None, x0, 0.0)
    return (inter, x0, float(res.x[3]))


def obstacle_entry_radial(
    dirs: np.ndarray, origin: np.ndarray, normals: np.ndarray, offsets: np.ndarray
) -> np.ndarray:
    u = np.asarray(dirs, float)
    n = np.asarray(normals, float)
    d = np.asarray(offsets, float)
    dot = u @ n.T
    num = (d - n @ np.asarray(origin, float))[None, :]
    pos, neg = (dot > 1e-12, dot < -1e-12)
    t_exit = np.where(pos, num / np.where(pos, dot, 1.0), np.inf).min(axis=1)
    t_enter = np.where(neg, num / np.where(neg, dot, -1.0), -np.inf).max(axis=1)
    hit = (t_enter >= 0.0) & (t_enter <= t_exit)
    return np.where(hit, t_enter, np.inf)


def _vertex_escape_faces(
    v: np.ndarray, nj: np.ndarray, dj: np.ndarray, f: np.ndarray
) -> list[int]:
    g = np.asarray(v, float) @ np.asarray(nj, float).T - np.asarray(dj, float)[None, :]
    gmax = g.max(axis=0)
    order: list[int] = [int(k) for k in np.argsort(-gmax) if gmax[k] > 0.0]
    order += [int(k) for k in np.argsort(-np.asarray(f, float))[:_R4_ESCAPE_FACES]]
    seen: set[int] = set()
    out: list[int] = []
    for k in order:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _vertex_escape_combos(cands: list[list[int]]) -> list[tuple[int, ...]]:
    from itertools import product

    base = [c[0] for c in cands]
    combos: list[tuple[int, ...]] = [tuple(base)]
    seen = {tuple(base)}
    for b in range(len(cands)):
        for k in cands[b][1:]:
            c = list(base)
            c[b] = k
            t = tuple(c)
            if t not in seen:
                seen.add(t)
                combos.append(t)
    for c in product(*[c[:_R4_ESCAPE_MULTI] for c in cands]):
        if c not in seen:
            seen.add(c)
            combos.append(c)
        if len(combos) >= _R4_ESCAPE_CAP:
            break
    return combos


def omega_scene_for_cell(
    verts: np.ndarray,
    c0: np.ndarray,
    obstacles,
    *,
    tree=None,
    reach: np.ndarray | None = None,
    uniq: list | None = None,
    rounds: int = 6,
    bodies_out: list | None = None,
) -> tuple[np.ndarray | None, list, np.ndarray | None, np.ndarray | None, list, bool]:
    from scipy.spatial import cKDTree

    v = np.asarray(verts, float)
    _kept: list[int] = []
    if not len(v):
        if bodies_out is not None:
            bodies_out[:] = _kept
        return (None, [], None, None, [], True)
    if tree is None:
        tree = cKDTree(np.asarray(obstacles.center, float))
    if reach is None:
        reach = np.asarray(obstacles.reach_radius, float)
    if uniq is None:
        uniq = [None] * int(obstacles.n)
    anchor = np.asarray(c0, float)
    ns: list = []
    groups: list = []
    for _round in range(int(rounds)):
        r_here = float(np.linalg.norm(v - anchor, axis=1).max())
        ns, ds, groups = ([], [], [])
        _kept = []
        for j in tree.query_ball_point(anchor, float(np.max(reach)) + r_here):
            if (
                np.linalg.norm(anchor - np.asarray(obstacles.center[j], float))
                > reach[j] + r_here
            ):
                continue
            if uniq[j] is None:
                uniq[j] = unique_halfspaces(*obstacles.body_halfspaces(int(j)))
            nj, dj = uniq[j]
            ns.append(nj)
            ds.append(dj)
            groups.append((nj, dj, np.asarray(obstacles.body_mesh(int(j))[0], float)))
            _kept.append(int(j))
        if not ns:
            break
        _viol = []
        for nj, dj, _w in groups:
            f = anchor @ nj.T - dj
            if float(f.max()) < 0.0:
                _viol.append((nj, dj, f))
        if not _viol:
            break

        def _escape_set(viol, override=None):
            _n, _d = ([], [])
            for _bi, (_nj, _dj, _f) in enumerate(viol):
                _k = (
                    override[1]
                    if override is not None and override[0] == _bi
                    else int(np.argmax(_f))
                )
                _n.append(np.atleast_1d(-_nj[_k]))
                _d.append(np.atleast_1d(-_dj[_k]))
            return (np.vstack(_n), np.concatenate(_d))

        def _escape_set_idx(viol, idx):
            _n, _d = ([], [])
            for (_nj, _dj, _f), _k in zip(viol, idx, strict=True):
                _n.append(np.atleast_1d(-_nj[_k]))
                _d.append(np.atleast_1d(-_dj[_k]))
            return (np.vstack(_n), np.concatenate(_d))

        _cands = [None]
        for _bi, (_nj, _dj, _f) in enumerate(_viol):
            for _k in np.argsort(_f)[::-1][:_R4_ESCAPE_FACES]:
                _cands.append((_bi, int(_k)))
        _best_margin, _best_x0 = (-np.inf, None)
        for _c in _cands:
            _en, _ed = _escape_set(_viol, _c)
            _i2, _x02, _m2 = clip_cell_by_halfspaces(v, _en, _ed)
            if float(_m2) > _best_margin:
                _best_margin, _best_x0 = (float(_m2), np.asarray(_x02, float))
        if _best_margin <= 1e-09 and _R4_VERTEX_FACES:
            _vcands = [_vertex_escape_faces(v, _nj, _dj, _f) for _nj, _dj, _f in _viol]
            for _c in _vertex_escape_combos(_vcands):
                _en, _ed = _escape_set_idx(_viol, _c)
                _i2, _x02, _m2 = clip_cell_by_halfspaces(v, _en, _ed)
                if float(_m2) > _best_margin:
                    _best_margin, _best_x0 = (float(_m2), np.asarray(_x02, float))
        if _best_margin <= 1e-09:
            if bodies_out is not None:
                bodies_out[:] = _kept
            return (None, list(groups), None, None, v, True)
        anchor = _best_x0
    if not ns:
        if bodies_out is not None:
            bodies_out[:] = _kept
        return (anchor, [], None, None, v, False)
    inside_any = any((float((anchor @ nj.T - dj).max()) < 0.0 for nj, dj, _w in groups))
    if inside_any:
        if bodies_out is not None:
            bodies_out[:] = _kept
        return (None, list(groups), None, None, v, True)
    if bodies_out is not None:
        bodies_out[:] = _kept
    return (anchor, list(groups), np.vstack(ns), np.concatenate(ds), v, False)


_ATTACH_CTX: dict | None = None
_ATTACH_UNIQ: list | None = None
WORKER_THREADPOOL_LIMIT: int | None = 1


def threadpool_limits_available() -> bool:
    try:
        import threadpoolctl
    except ImportError:
        return False
    return True


@contextmanager
def worker_threadpool_limits(limit: int | None = None):
    if limit is None:
        limit = WORKER_THREADPOOL_LIMIT
    if limit is None or int(limit) <= 0:
        yield False
        return
    try:
        import threadpoolctl
    except ImportError:
        yield False
        return
    with threadpoolctl.threadpool_limits(limits=int(limit)):
        yield True


def _attach_serial(idx, rooms, obstacles, tree, reach, uniq) -> list[tuple]:
    out: list[tuple] = []
    for i in idx:
        v = np.asarray(rooms.verts[rooms.vptr[i] : rooms.vptr[i + 1]], float)
        c0 = np.asarray(rooms.centroid[i], float)
        anchor, groups, ns, ds, _v, is_bad = omega_scene_for_cell(
            v, c0, obstacles, tree=tree, reach=reach, uniq=uniq
        )
        out.append((int(i), list(groups), ns, ds, anchor, bool(is_bad)))
    return out


def _attach_bodies(idx, rooms, obstacles, tree, reach, uniq) -> list[tuple]:
    out: list[tuple] = []
    for i in idx:
        v = np.asarray(rooms.verts[rooms.vptr[i] : rooms.vptr[i + 1]], float)
        c0 = np.asarray(rooms.centroid[i], float)
        bodies: list[int] = []
        anchor, _groups, _ns, _ds, _v, is_bad = omega_scene_for_cell(
            v, c0, obstacles, tree=tree, reach=reach, uniq=uniq, bodies_out=bodies
        )
        out.append((int(i), bodies, anchor, bool(is_bad)))
    return out


def _attach_rebuild(chunks, uniq, obstacles) -> list[tuple]:
    scenes: list[tuple] = []
    for chunk in chunks:
        for i, bodies, anchor, is_bad in chunk:
            if not bodies:
                scenes.append((i, [], None, None, anchor, is_bad))
                continue
            groups = []
            for j in bodies:
                if uniq[j] is None:
                    uniq[j] = unique_halfspaces(*obstacles.body_halfspaces(int(j)))
                nj, dj = uniq[j]
                groups.append(
                    (nj, dj, np.asarray(obstacles.body_mesh(int(j))[0], float))
                )
            if is_bad:
                scenes.append((i, groups, None, None, anchor, True))
                continue
            scenes.append(
                (
                    i,
                    groups,
                    np.vstack([g[0] for g in groups]),
                    np.concatenate([g[1] for g in groups]),
                    anchor,
                    False,
                )
            )
    return scenes


def _attach_chunk(idx: list[int]) -> list[tuple]:
    global _ATTACH_UNIQ
    with worker_threadpool_limits():
        ctx = _ATTACH_CTX
        if _ATTACH_UNIQ is None:
            _ATTACH_UNIQ = [None] * int(ctx["obstacles"].n)
        return _attach_bodies(
            idx, ctx["rooms"], ctx["obstacles"], ctx["tree"], ctx["reach"], _ATTACH_UNIQ
        )


def attach_omega_constraints(
    rooms: FineRooms,
    obstacles,
    *,
    cells: np.ndarray | None = None,
    log: Callable[[str], None] | None = None,
    workers: int = 1,
) -> FineRooms:
    from scipy.spatial import cKDTree

    n = rooms.n_cell
    reach = np.asarray(obstacles.reach_radius, float)
    tree = cKDTree(np.asarray(obstacles.center, float))
    if cells is None:
        index: range | list[int] = range(n)
        obs_n: list[np.ndarray | None] = [None] * n
        obs_d: list[np.ndarray | None] = [None] * n
        obs_groups: list[list | None] = [None] * n
        bad = np.zeros(n, bool)
        n_scope = n
    else:
        index = [int(c) for c in np.asarray(cells, np.int64)]
        obs_n = list(rooms.obs_n)
        obs_d = list(rooms.obs_d)
        obs_groups = list(rooms.obs_groups)
        bad = np.asarray(rooms.obs_bad_anchor, bool).copy()
        n_scope = len(index)
    anchor_new = np.asarray(rooms.centroid, float).copy()
    moved = 0
    uniq: list[tuple[np.ndarray, np.ndarray] | None] = [None] * int(obstacles.n)
    n_hit, n_face = (0, 0)
    if int(workers) <= 0:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    workers = max(1, int(workers))
    if workers > 1 and n_scope > 4 * workers:
        global _ATTACH_CTX
        parts = [
            [int(index[k]) for k in p]
            for p in np.array_split(np.arange(n_scope), workers * 4)
        ]
        _ATTACH_CTX = {
            "rooms": rooms,
            "obstacles": obstacles,
            "tree": tree,
            "reach": reach,
        }
        if log is not None:
            _cap = WORKER_THREADPOOL_LIMIT
            _cap_s = (
                "unlimited (threadpoolctl unavailable ⇒ honest fallback)"
                if (_cap is None or int(_cap) <= 0) or not threadpool_limits_available()
                else f"BLAS/OpenMP ≤ {int(_cap)} thread/worker"
            )
            log(f"  Ω′: {workers}w x {len(parts)} chunks (= serial bitwise; {_cap_s})")
        try:
            with mp.get_context("fork").Pool(workers) as pool:
                chunks = pool.map(_attach_chunk, parts, chunksize=1)
        finally:
            _ATTACH_CTX = None
        scenes = _attach_rebuild(chunks, uniq, obstacles)
    else:
        scenes = _attach_serial(index, rooms, obstacles, tree, reach, uniq)
    for i, groups, ns, ds, anchor, is_bad in scenes:
        if not groups:
            continue
        obs_groups[i] = groups
        if is_bad:
            bad[i] = True
            continue
        obs_n[i], obs_d[i] = (ns, ds)
        c0 = np.asarray(rooms.centroid[i], float)
        if anchor is not None and (not np.array_equal(anchor, c0)):
            anchor_new[i] = anchor
            moved += 1
        n_hit += 1
        n_face += sum((len(x) for x in ns))
    rooms.obs_n = obs_n
    rooms.obs_d = obs_d
    rooms.obs_groups = obs_groups
    rooms.obs_bad_anchor = bad
    rooms.centroid = anchor_new
    if log is not None:
        log(
            f"  Ω′ constraint: {n_hit} / {n_scope} cells carry obstacle halfspaces, {n_face} faces in total (mean {n_face / max(n_hit, 1):.0f}) (the remaining radial fields are bitwise unchanged)"
        )
        log(
            f"  anchor in body ⇒ switch anchor (Chebyshev centre of cell ∩ escape halfspace): success {moved}; still unsolvable (0, refused at delivery) {int(bad.sum())}"
        )
    return rooms


def sphere_faces(dirs: np.ndarray) -> np.ndarray:
    from scipy.spatial import ConvexHull

    d = np.asarray(dirs, float)
    hull = ConvexHull(d)
    sim = np.asarray(hull.simplices, np.int64).copy()
    v0, v1, v2 = (d[sim[:, 0]], d[sim[:, 1]], d[sim[:, 2]])
    flip = (
        np.einsum(
            "ij,ij->i",
            np.cross(v1 - v0, v2 - v0),
            np.asarray(hull.equations[:, :3], float),
        )
        < 0.0
    )
    sim[flip, 1], sim[flip, 2] = (sim[flip, 2].copy(), sim[flip, 1].copy())
    return sim


def star_volumes(radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p = np.asarray(radii, float)[:, :, None] * np.asarray(dirs, float)[None, :, :]
    a, b, c = (p[:, faces[:, 0]], p[:, faces[:, 1]], p[:, faces[:, 2]])
    tet = np.einsum("nij,nij->ni", a, np.cross(b, c))
    return np.abs(tet.sum(axis=1)) / 6.0


class RoomStarvedError(RuntimeError):
    pass


def starved_fraction(star: np.ndarray, targets: np.ndarray) -> tuple[float, int, float]:
    star = np.asarray(star, float)
    tg = np.asarray(targets, float)
    if star.shape != tg.shape:
        raise ValueError(f"star{star.shape} and targets{tg.shape} shapes differ")
    ok = np.isfinite(tg) & (tg > 0)
    if not ok.any():
        return (0.0, 0, float("nan"))
    ratio = np.where(ok, star / np.where(ok, tg, 1.0), np.nan)
    bad = ok & (ratio < 1.0)
    return (
        float(bad.sum()) / float(ok.sum()),
        int(bad.sum()),
        float(np.nanmedian(ratio)),
    )


def enforce_cells_not_starved(
    rooms: FineRooms,
    cells: np.ndarray,
    dirs: np.ndarray,
    targets: np.ndarray,
    *,
    tol: float = 0.05,
    workers: int = 1,
    log=None,
    raise_on_fail: bool = True,
) -> dict:
    faces = sphere_faces(dirs)
    star = screen_star_volumes(rooms, cells, dirs, faces, workers=workers)
    frac, n_bad, p50 = starved_fraction(star, targets)
    msg = f"[R5] cells starved below target: {n_bad}/{len(cells)} with star room/target < 1 = {frac * 100:.2f} % (ratio p50 {p50:.3f}, tolerance {tol * 100:.1f} %)"
    if not raise_on_fail:
        msg += " (diagnostic mode, does not block; the final per-particle volume gate decides)"
    if log is not None:
        log(msg)
    else:
        print(msg)
    if frac > float(tol) and raise_on_fail:
        raise RoomStarvedError(
            msg
            + "\n⇒ seeding starved the cells: delivered volume is capped by the room (volume = raw·min(fit,1)³), so neither scaling nor carving can reach the target. Place seeds only where the flat axis faces the paste, or cut the seed count."
        )
    return {"starved_fraction": frac, "n_starved": n_bad, "ratio_p50": p50}


def room_free_volumes(
    rooms: FineRooms, dirs: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    out = np.empty(rooms.n_cell, float)
    for i in range(rooms.n_cell):
        out[i] = float(star_volumes(rooms.radial(i, d)[None, :], d, f)[0])
    return out


def star_volume_centroid(
    radii: np.ndarray, dirs: np.ndarray, faces: np.ndarray, anchor: np.ndarray
) -> tuple[float, np.ndarray]:
    a0 = np.asarray(anchor, float)
    p = a0[None, :] + np.asarray(radii, float)[:, None] * np.asarray(dirs, float)
    a, b, c = (p[faces[:, 0]], p[faces[:, 1]], p[faces[:, 2]])
    tet = np.einsum("ij,ij->i", a - a0, np.cross(b - a0, c - a0)) / 6.0
    vol = float(tet.sum())
    if not np.isfinite(vol) or abs(vol) < 1e-30:
        return (0.0, a0.copy())
    cen = (a + b + c + a0) / 4.0
    return (vol, (cen * tet[:, None]).sum(axis=0) / vol)


def _anchor_legal(rooms: FineRooms, cell: int, anchor: np.ndarray) -> bool:
    _, _, normals, offsets = rooms.hull(cell)
    if float((normals @ anchor - offsets).max()) > -1e-09:
        return False
    groups = rooms.obs_groups[cell] if rooms.obs_groups is not None else None
    if groups:
        for nj, dj, _wv in groups:
            if float((nj @ anchor - dj).max()) < 0.0:
                return False
    return True


def refine_room_anchor(
    rooms: FineRooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    iters: int = 3,
    damping: float = 1.0,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    best_a = np.asarray(rooms.centroid[cell] if start is None else start, float).copy()
    r = rooms.radial(cell, d, best_a)
    if not np.isfinite(r).all():
        return (best_a, 0.0, 0.0)
    best_v = float(star_volumes(r[None, :], d, f)[0])
    v0 = best_v
    a = best_a
    for _ in range(max(int(iters), 0)):
        r = rooms.radial(cell, d, a)
        if not np.isfinite(r).all() or np.any(r <= 0.0):
            break
        _, cen = star_volume_centroid(r, d, f, a)
        cand = a + float(damping) * (np.asarray(cen, float) - a)
        if float(np.linalg.norm(cand - a)) < 1e-09 or not _anchor_legal(
            rooms, cell, cand
        ):
            break
        rc = rooms.radial(cell, d, cand)
        if not np.isfinite(rc).all():
            break
        vc = float(star_volumes(rc[None, :], d, f)[0])
        if vc <= best_v:
            break
        best_a, best_v, a = (cand, vc, cand)
    return (best_a, best_v, v0)


def improve_omega_anchors(
    rooms: FineRooms,
    obstacles,
    cells: np.ndarray,
    targets: np.ndarray,
    *,
    dirs: np.ndarray,
    faces: np.ndarray,
    kappa: float = 1.0,
    iters: int = 3,
    batch: int = 256,
    log: Callable[[str], None] | None = None,
) -> dict:

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    cells = np.asarray(cells, np.int64)
    tgt = np.asarray(targets, float)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)

    def _screen(sel: np.ndarray | None = None) -> np.ndarray:
        idx = np.arange(len(cells)) if sel is None else np.asarray(sel, np.int64)
        out = np.zeros(len(idx))
        for s0 in range(0, len(idx), int(batch)):
            sl = slice(s0, min(s0 + int(batch), len(idx)))
            for j, cell in enumerate(cells[idx[sl]]):
                r = rooms.radial(int(cell), d)
                out[s0 + j] = (
                    0.0
                    if not np.isfinite(r).all()
                    else float(star_volumes(r[None, :], d, f)[0])
                )
        return out

    t0 = time.time()
    v_before = _screen()
    lim = np.flatnonzero(v_before < tgt / max(float(kappa), 1e-06))
    _log(
        f"  anchor refinement: < target/{kappa:g} {len(lim)} / {len(cells)} cells (material {tgt[lim].sum():.3f} mm³, missing {float(np.maximum(tgt[lim] - v_before[lim], 0).sum()):.3f} mm³), screen {time.time() - t0:.0f}s"
    )
    if not len(lim):
        return {
            "n_screen": int(len(cells)),
            "n_limited": 0,
            "n_improved": 0,
            "star_limited_before": 0,
            "star_limited_after": 0,
            "deficit_before_mm3": 0.0,
            "deficit_after_mm3": 0.0,
            "seconds": float(time.time() - t0),
        }
    keep = {k: list(getattr(rooms, k)) for k in ("obs_n", "obs_d", "obs_groups")}
    keep["centroid"] = np.asarray(rooms.centroid, float).copy()
    keep["bad"] = np.asarray(rooms.obs_bad_anchor, bool).copy()
    seed = np.asarray(rooms.centroid, float).copy()
    new_a = np.zeros((len(lim), 3))
    for j, cell in enumerate(cells[lim]):
        a, _v, _v0 = refine_room_anchor(rooms, int(cell), d, f, iters=int(iters))
        new_a[j] = a
    moved = int(np.sum(np.linalg.norm(new_a - seed[cells[lim]], axis=1) > 1e-09))
    seed[cells[lim]] = new_a
    rooms.centroid = seed
    rooms = attach_omega_constraints(rooms, obstacles, log=None)
    t1 = time.time()
    v_after = v_before.copy()
    v_after[lim] = _screen(lim)
    _log(
        f"  anchor refinement: moved {moved} anchors, re-attached Ω′ and re-evaluated (only the moved {len(lim)} / {len(cells)} cells) {time.time() - t1:.0f}s"
    )
    worse = np.flatnonzero(v_after < v_before - 1e-12)
    if len(worse):
        bad_new = np.asarray(rooms.obs_bad_anchor, bool)
        cells_w = cells[worse]
        prev_bad = keep["bad"][cells_w] & ~bad_new[cells_w]
        for cell in cells_w:
            rooms.obs_n[cell] = keep["obs_n"][cell]
            rooms.obs_d[cell] = keep["obs_d"][cell]
            rooms.obs_groups[cell] = keep["obs_groups"][cell]
            rooms.centroid[cell] = keep["centroid"][cell]
            rooms.obs_bad_anchor[cell] = keep["bad"][cell]
        v_after[worse] = v_before[worse]
        _log(
            f"  anchor fix: {len(worse)} cells worse after refinement ({int(prev_bad.sum())} of them became empty rooms ⇒ per-cell revert to the original anchor"
        )
    lim_a = v_after < tgt / max(float(kappa), 1e-06)
    rep = {
        "n_screen": int(len(cells)),
        "n_limited": int(len(lim)),
        "n_improved": int(np.sum(v_after[lim] > v_before[lim] + 1e-12)),
        "n_moved_anchor": moved,
        "n_worse_reverted": int(len(worse)),
        "star_limited_before": int(len(lim)),
        "star_limited_after": int(lim_a.sum()),
        "deficit_before_mm3": float(np.maximum(tgt[lim] - v_before[lim], 0).sum()),
        "deficit_after_mm3": float(np.maximum(tgt - v_after, 0).sum()),
        "star_over_target_p50_before": float(np.median(v_before[lim] / tgt[lim])),
        "star_over_target_p50_after": float(
            np.median(np.maximum(v_after[lim], 1e-30) / tgt[lim])
        ),
        "seconds": float(time.time() - t0),
        "note": "only the anchor and the Ω′ constraints recomputed from it move; weights untouched ⇒ partition / cells / solver target book unchanged",
    }
    _log(
        f"  anchor refinement: limited {rep['star_limited_before']} → {rep['star_limited_after']}, deficit {rep['deficit_before_mm3']:.3f} → {rep['deficit_after_mm3']:.3f} mm³ star/material median {rep['star_over_target_p50_before']:.3f} → {rep['star_over_target_p50_after']:.3f}"
    )
    return rep


def cell_frame(verts: np.ndarray) -> np.ndarray:
    x = np.asarray(verts, float) - np.mean(verts, axis=0)
    evals, evecs = np.linalg.eigh(np.cov(x.T))
    ext = np.array([np.ptp(x @ evecs[:, k]) for k in range(3)])
    rot = evecs[:, np.argsort(-ext)]
    if np.linalg.det(rot) < 0:
        rot[:, 0] *= -1.0
    return rot


def cell_form_ratios(
    verts: np.ndarray, rot_cell: np.ndarray | None = None
) -> tuple[float, float]:
    x = np.asarray(verts, float)
    x = x - x.mean(axis=0)
    rot = cell_frame(x) if rot_cell is None else np.asarray(rot_cell, float)
    p = x @ rot
    ptp = np.sort(p.max(axis=0) - p.min(axis=0))[::-1]
    return (float(ptp[0] / max(ptp[1], 1e-30)), float(ptp[1] / max(ptp[2], 1e-30)))


def cell_matched_form(
    e_t: float, f_t: float, e_c: float, f_c: float, *, max_boost: float = 2.0
) -> tuple[float, float]:
    e_t, f_t = (max(float(e_t), 1.0), max(float(f_t), 1.0))
    e_c, f_c = (max(float(e_c), 1.0), max(float(f_c), 1.0))
    m = max(float(max_boost), 1.0)
    e_eff = min(max(e_t, e_c), e_t * m)
    f_eff = min(max(f_t, f_c), f_t * m)
    return (float(e_eff), float(f_eff))


SHAPE_BASE_MIN_RHO: float = 0.4


def shape_mapped_base(
    verts: np.ndarray,
    cent: np.ndarray,
    rot_cell: np.ndarray,
    dirs: np.ndarray,
    tgt_ratio: np.ndarray,
    base_room: np.ndarray,
    tex,
    vol_t: float,
    *,
    headroom: float = 1.02,
    ladder: tuple[float, ...] = (1.0, 1.3, 1.7, 2.2, 3.0),
):
    from laguerre_core.free_domain._room_place import cell_halfspaces

    loc = (np.asarray(verts, float) - np.asarray(cent, float)) @ np.asarray(
        rot_cell, float
    )
    e = np.ptp(loc, axis=0)
    order = np.argsort(-e)
    e_s = e[order]
    t = np.asarray(tgt_ratio, float)
    t = t / max(float(t.max()), 1e-30)
    s0 = (float(np.prod(e_s)) / max(float(np.prod(t)), 1e-30)) ** (1.0 / 3.0)
    n, d = cell_halfspaces(verts)
    b = np.asarray(d, float) - np.asarray(n, float) @ np.asarray(cent, float)
    rot = np.asarray(rot_cell, float)
    nr = np.asarray(n, float) @ rot
    for f in ladder:
        k_s = t * (s0 * float(f)) / e_s
        if np.any(k_s <= 1e-09):
            continue
        k = np.empty(3)
        k[order] = k_s
        m = nr / k @ rot.T
        nd = np.asarray(dirs, float) @ m.T
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = b[None, :] / nd
        tt = np.where(nd > 1e-12, tt, np.inf)
        r_map = tt.min(axis=1)
        r_map = np.where(np.isfinite(r_map), r_map, 0.0)
        base = np.minimum(np.asarray(base_room, float), r_map)
        v = float(tex.vol_area(base[:, None])[0][0])
        if v >= float(vol_t) * float(headroom):
            return (base, loc * k[None, :])
    return None


INS_BASE_HEADROOM: float = 1.005


def shape_inscribed_base(
    verts: np.ndarray,
    cent: np.ndarray,
    rot_cell: np.ndarray,
    dirs: np.ndarray,
    semi: np.ndarray,
    base_room: np.ndarray,
    tex,
    vol_t: float,
    *,
    headroom: float = INS_BASE_HEADROOM,
):
    rot = np.asarray(rot_cell, float)
    r_ell = np.asarray(ellipsoid_radial(dirs, np.asarray(semi, float), rot)[0], float)
    room = np.asarray(base_room, float)
    m = (r_ell > 1e-12) & np.isfinite(room)
    if not m.any():
        return None
    s = float(np.min(room[m] / r_ell[m]))
    if not np.isfinite(s) or s <= 1e-09:
        return None
    base = s * r_ell
    if float(tex.vol_area(base[:, None])[0][0]) < float(vol_t) * float(headroom):
        return None
    hull_verts = (s * np.asarray(semi, float))[None, :] * np.asarray(tex.dirs, float)
    return (base, hull_verts, np.asarray(tex.faces, np.int64))


SYNTH_BASE_INFLATE: float = 1.35


def synthetic_base(
    rot_cell: np.ndarray,
    dirs: np.ndarray,
    semi: np.ndarray,
    tex,
    *,
    inflate: float = SYNTH_BASE_INFLATE,
):
    a = np.maximum(np.asarray(semi, float), 1e-30) * float(inflate) ** (1.0 / 3.0)
    base = np.asarray(ellipsoid_radial(dirs, a, np.asarray(rot_cell, float))[0], float)
    hull_verts = a[None, :] * np.asarray(tex.dirs, float)
    return (base, hull_verts, np.asarray(tex.faces, np.int64))


def ellipsoid_radial(dirs: np.ndarray, semi: np.ndarray, rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, float)
    if rot.ndim == 2:
        rot = rot[None, ...]
    semi = np.atleast_2d(np.asarray(semi, float))
    u = np.einsum("mj,nji->mni", np.asarray(dirs, float), rot)
    q = np.einsum("mni,ni->nm", u * u, 1.0 / semi**2)
    return 1.0 / np.sqrt(np.maximum(q, 1e-300))


def carve_in_cell(
    tex: CarveTexture,
    base0: np.ndarray,
    hull_verts: np.ndarray,
    hull_faces: np.ndarray,
    rot: np.ndarray,
    tgt_vol: float,
    tgt_psi: float,
    tgt_ratio: np.ndarray,
    *,
    seed: int,
    iters: int,
    q: float,
    form_iters: int,
    form_tol: float,
    headroom: float = 1.005,
    amplitude: float | None = None,
    mtd_target: float | None = None,
):
    local = tex.dirs @ rot

    def radial_k(k: np.ndarray) -> np.ndarray:
        if np.all(k >= 1.0):
            return base0
        return np.minimum(
            base0,
            radial_function(
                local, hull_verts * k[None, :], hull_faces, origin=np.zeros(3)
            ),
        )

    joint = None
    if (
        mtd_target is not None
        and np.isfinite(float(mtd_target))
        and (amplitude is not None)
    ):
        from laguerre_core.free_domain._joint_texture import JointTextureFit

        joint = JointTextureFit(tex, seed, q)
    k = np.ones(3)
    best = None
    stalled = 0
    for _ in range(max(int(form_iters), 1)):
        base = radial_k(k)
        v_base, _ = tex.vol_area(base[:, None])
        if float(v_base[0]) < tgt_vol * headroom:
            if joint is not None:
                from scipy.optimize import brentq

                def volume_margin(lam, k=k):
                    vv, _ = tex.vol_area(radial_k(1.0 + lam * (k - 1.0))[:, None])
                    return float(vv[0]) - tgt_vol * headroom

                lo = (
                    max(0.0, brentq(volume_margin, 0.0, 1.0, xtol=1e-06) - 1e-06)
                    if volume_margin(0.0) > 0.0
                    else 0.0
                )
            else:
                lo, hi = (0.0, 1.0)
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    vv, _ = tex.vol_area(radial_k(1.0 + mid * (k - 1.0))[:, None])
                    if float(vv[0]) >= tgt_vol * headroom:
                        lo = mid
                    else:
                        hi = mid
            k = 1.0 + lo * (k - 1.0)
            base = radial_k(k)
        if joint is not None and np.any(base):
            out = joint.fit(
                base, tgt_vol, tgt_psi, max(float(mtd_target), 0.0), float(amplitude)
            )
        else:
            out = tex.carve(
                base[:, None],
                1.0,
                np.array([tgt_psi]),
                np.array([tgt_vol]),
                seed=seed,
                iters=iters,
                q=q,
                amplitude=None if amplitude is None else np.array([float(amplitude)]),
            )
        if not np.any(out.radii):
            return (out, k.copy(), float("inf"), float("inf"))
        rel = tex.target_rel_extents(out.radii)
        err = float(np.abs(rel / tgt_ratio[None, :] - 1.0).max())
        score = err
        if joint is not None and out.mtd_over_r is not None:
            e_rel = rel[0, 0] / rel[0, 1] / (tgt_ratio[0] / tgt_ratio[1])
            f_rel = rel[0, 1] / rel[0, 2] / (tgt_ratio[1] / tgt_ratio[2])
            score = max(
                abs(float(e_rel) - 1.0),
                abs(float(f_rel) - 1.0),
                abs(float(out.sphericity[0]) / tgt_psi - 1.0),
                abs(float(out.mtd_over_r[0]) - float(mtd_target))
                / max(float(mtd_target), 1e-05),
            )
        if best is None or score < best[0]:
            stalled = 0 if best is None or best[0] - score > 0.0005 else stalled + 1
            best = (
                score,
                out,
                k.copy(),
                float(
                    np.abs(
                        tex.target_rel_extents(base[:, None]) / tgt_ratio[None, :] - 1.0
                    ).max()
                ),
                err,
            )
        else:
            stalled += 1
        if err <= form_tol:
            break
        if joint is not None and stalled >= 2:
            break
        ratio = rel / tgt_ratio[None, :]
        k_new = ratio.min(axis=1, keepdims=True) / ratio
        k = k * np.minimum(1.0, 1.0 - 0.5 * (1.0 - k_new[0]))
    return (best[1], best[2], best[4], best[3])


@dataclass
class FineDelivery:
    particle_ids: np.ndarray
    centroids: np.ndarray
    rotations: np.ndarray
    radii: np.ndarray
    target_volume: np.ndarray
    volume: np.ndarray
    volume_error: np.ndarray
    fit: np.ndarray
    thin_ratio: np.ndarray
    refused: np.ndarray
    refuse_reason: np.ndarray
    residual: np.ndarray
    psi: np.ndarray
    elongation: np.ndarray
    flatness: np.ndarray
    target_psi: np.ndarray
    target_elongation: np.ndarray
    target_flatness: np.ndarray
    volume_tol: float
    refused_attempt: np.ndarray
    recovered: np.ndarray
    fallback: np.ndarray | None = None
    fallback_reason: np.ndarray | None = None
    n_recovered: int = 0
    raw_volume: np.ndarray | None = None
    fit_attempt: np.ndarray | None = None
    form_err: np.ndarray | None = None
    base_err: np.ndarray | None = None
    shrink_k: np.ndarray | None = None
    vertex_replaced: np.ndarray | None = None
    vertex_replace_lambda: np.ndarray | None = None
    vertex_replace_source: np.ndarray | None = None
    vertex_replace_form_err: np.ndarray | None = None
    wall_contact_area_frac: np.ndarray | None = None
    delivery_arm: np.ndarray | None = None
    placement_shift_mm: np.ndarray | None = None
    placement_scale: np.ndarray | None = None
    envelope_vertex_contact_frac: np.ndarray | None = None
    native_meshes: dict | None = None
    native_eligibility_rejected: np.ndarray | None = None
    native_eligibility_reason: np.ndarray | None = None
    fallback_amplitude: np.ndarray | None = None
    fallback_source: np.ndarray | None = None
    native_allocations: dict | None = None
    fallback_form_refinement: dict | None = None
    texture_alpha: np.ndarray | None = None
    generation_template: np.ndarray | None = None
    generation_seed: np.ndarray | None = None

    @property
    def delivered(self) -> np.ndarray:
        return ~self.refused

    def summary(self) -> dict:
        ok = self.delivered
        ref = self.refused
        tgt = float(self.target_volume.sum())
        fb = (
            np.zeros(len(self.radii), bool)
            if self.fallback is None
            else np.asarray(self.fallback, bool)
        )
        fb = fb & ok

        def _shape_errors(mask: np.ndarray) -> dict:
            if not mask.any():
                return {"n": 0}
            out = {"n": int(mask.sum())}
            for name, got, want in (
                ("sphericity", self.psi, self.target_psi),
                ("elongation", self.elongation, self.target_elongation),
                ("flatness", self.flatness, self.target_flatness),
            ):
                err = (
                    np.abs(
                        np.asarray(got, float)[mask]
                        / np.maximum(np.asarray(want, float)[mask], 1e-30)
                        - 1.0
                    )
                    * 100.0
                )
                err = err[np.isfinite(err)]
                out[name] = {
                    "p50_pct": float(np.median(err)) if len(err) else float("nan"),
                    "mean_pct": float(err.mean()) if len(err) else float("nan"),
                    "max_pct": float(err.max()) if len(err) else float("nan"),
                }
            return out

        normal = ok & ~fb
        n_refused = int(ref.sum())
        n_demoted = int(fb.sum())
        n_normal = int(normal.sum())
        return {
            "n": int(len(self.radii)),
            "n_delivered": n_normal,
            "n_demoted": n_demoted,
            "n_delivered_total": int(ok.sum()),
            "n_refused": n_refused,
            "accounting_ok": bool(
                n_normal + n_demoted + n_refused == int(len(self.radii))
            ),
            "fallback_reasons": {}
            if self.fallback_reason is None
            else {
                str(r): int((np.asarray(self.fallback_reason)[fb] == r).sum())
                for r in np.unique(np.asarray(self.fallback_reason)[fb])
                if r
            },
            "shape_normal": _shape_errors(normal),
            "shape_fallback": _shape_errors(fb),
            "texture_alpha_p10_p50_p90": np.percentile(
                self.texture_alpha[np.isfinite(self.texture_alpha) & normal],
                [10, 50, 90],
            ).tolist()
            if self.texture_alpha is not None
            and np.any(np.isfinite(self.texture_alpha) & normal)
            else None,
            "n_generated_from_bank": int(
                np.sum((self.generation_template >= 0) & normal)
            )
            if self.generation_template is not None
            else 0,
            "refused_material_mm3": float(self.target_volume[ref].sum()),
            "refused_material_pct": float(100.0 * self.target_volume[ref].sum() / tgt),
            "refused_reasons": {
                r: int((self.refuse_reason == r).sum())
                for r in np.unique(self.refuse_reason)
                if r
            },
            "volume_tol": float(self.volume_tol),
            "delivered_volume_total_mm3": float(self.volume[ok].sum()),
            "target_volume_total_mm3": tgt,
            "volume_error_total_pct": float(
                100.0 * (self.volume[ok].sum() / self.target_volume[ok].sum() - 1.0)
                if ok.any()
                else 0.0
            ),
            "volume_error_abs_p50_pct": float(
                np.median(np.abs(self.volume_error[ok])) * 100.0 if ok.any() else 0.0
            ),
            "volume_error_abs_max_pct": float(
                np.abs(self.volume_error[ok]).max() * 100.0 if ok.any() else 0.0
            ),
            "fallback_volume_error_abs_max_rel": float(
                np.abs(self.volume_error[fb]).max()
            )
            if fb.any()
            else 0.0,
            "fit_p05": float(np.percentile(self.fit[ok], 5))
            if ok.any()
            else float("nan"),
            "n_recovered": int(self.n_recovered),
            "n_native_meshes": len(self.native_meshes or {}),
            "n_native_eligibility_rejected": int(
                np.asarray(self.native_eligibility_rejected, bool).sum()
            )
            if self.native_eligibility_rejected is not None
            else 0,
            "native_eligibility_rejected_by_reason": {}
            if self.native_eligibility_reason is None
            else {
                str(r): int((np.asarray(self.native_eligibility_reason) == r).sum())
                for r in np.unique(np.asarray(self.native_eligibility_reason))
                if r
            },
            "material_population_complete": not bool(ref.any()),
            "n_connected_cell_transfers": len(self.native_allocations or {}),
            "connected_cell_transfers": self.native_allocations or {},
            "n_vertex_replaced": int(np.asarray(self.vertex_replaced, bool).sum())
            if self.vertex_replaced is not None
            else 0,
            "vertex_replace_sources": {}
            if self.vertex_replace_source is None
            else {
                str(src): int((np.asarray(self.vertex_replace_source) == src).sum())
                for src in np.unique(np.asarray(self.vertex_replace_source))
                if str(src)
            },
            "containment_residual_max_mm": float(np.max(self.residual[ok]))
            if ok.any()
            else 0.0,
            "containment_ok": bool(np.max(self.residual[ok]) <= CONTAINMENT_TOL_MM)
            if ok.any()
            else True,
        }


_WORKER: dict | None = None


def reweight_for_star_margin(
    points: np.ndarray,
    weights: np.ndarray,
    cell_of: np.ndarray,
    targets: np.ndarray,
    *,
    kappa: float = 0.95,
    subdiv: int = 2,
    iters: int = 12,
    probe: float | None = None,
    v_min_mm3: float = 0.001,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    from scipy.spatial import ConvexHull
    from laguerre_core.free_domain._carve import CarveTexture, icosphere
    from laguerre_core.tessellation.tessellation_backend import run_geogram_tessellation

    pts = np.asarray(points, float)
    w_orig = np.asarray(weights, float).copy()
    w = w_orig.copy()
    cells = np.asarray(cell_of, np.int64)
    tgt = np.asarray(targets, float)
    dirs, _ = icosphere(int(subdiv))
    tex = CarveTexture(int(subdiv), l_min=2, l_max=24, alpha=0.8)
    lim = float(pts.max()) + 1e-09

    def _tess(weights: np.ndarray):
        out = run_geogram_tessellation(
            points=pts,
            weights=weights,
            domain_spec={"type": "box", "limits": np.array([[0.0, lim]] * 3)},
            logger=None,
        )
        vol = np.zeros(len(pts))
        verts: list[np.ndarray | None] = [None] * len(pts)
        cent = np.zeros((len(pts), 3))
        for c in out:
            i = int(c.id)
            v = np.asarray(c.vertices, float)
            _, f0 = np.unique(v, axis=0, return_index=True)
            verts[i] = v[np.sort(f0)]
            cent[i] = np.asarray(c.centroid, float)
            vol[i] = float(c.volume)
        return (vol, verts, cent)

    def _star(verts, cent, idx, sel):
        got = np.full(len(idx), np.nan)
        for j, i in enumerate(idx):
            v = verts[int(i)]
            if v is None or len(np.asarray(v)) < 4:
                continue
            try:
                h = ConvexHull(np.asarray(v, float))
            except Exception:
                continue
            n, o = (h.equations[:, :3], -h.equations[:, 3])
            dot = dirs @ n.T
            ok = dot > 1e-12
            t = np.where(
                ok, (o - n @ cent[int(i)])[None, :] / np.where(ok, dot, 1.0), np.inf
            ).min(axis=1)
            got[j] = tex.vol_area(t[:, None])[0][0]
        return got

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    v0, verts0, cent0 = _tess(w)
    base_zero = int((v0[cells] <= 0).sum())
    base_miss = int(sum((verts0[int(i)] is None for i in cells)))
    s0 = _star(verts0, cent0, cells, None)
    ratio = float(np.nanmedian(s0 / np.maximum(v0[cells], 1e-30)))
    if not np.isfinite(ratio) or ratio <= 0:
        ratio = 1.0
    need = tgt / max(ratio, 1e-06)
    elig = v0[cells] >= float(v_min_mm3)
    _lim = np.isfinite(s0) & (s0 < tgt / max(float(kappa), 1e-06)) & elig
    z = np.flatnonzero(_lim)
    hist = [
        {
            "iter": 0,
            "n_star_limited": int(len(z)),
            "star_over_target_p50": float(np.median(s0 / tgt)),
            "star_over_cell": ratio,
            "cell_sum_mm3": float(v0[cells].sum()),
            "baseline_zero_volume": base_zero,
            "baseline_missing": base_miss,
        }
    ]
    if not len(z):
        return (
            w,
            {
                "kappa": float(kappa),
                "n_star_limited": 0,
                "history": hist,
                "note": "no star-limited cells, weights unchanged",
            },
        )
    probe_v = (
        float(probe)
        if probe is not None
        else 0.02 * float(np.median(v0[cells[z]])) ** (2.0 / 3.0)
    )
    _log(
        f"  room margin: {len(z)} cells (v ≥ {v_min_mm3:g} mm³), probe {probe_v:.2e} mm²"
    )
    for it in range(int(iters)):
        w_probe = w.copy()
        w_probe[cells[z]] += probe_v
        v1, _, _ = _tess(w_probe)
        grad = (v1[cells[z]] - v0[cells[z]]) / max(probe_v, 1e-30)
        resp = grad > 0.02 * np.maximum(v1[cells[z]], 1e-12) ** (1.0 / 3.0)
        raw = np.where(resp, (need[z] - v1[cells[z]]) / np.maximum(grad, 1e-12), 0.0)
        delta = np.clip(raw, 0.0, probe_v)
        if not resp.any():
            hist.append(
                {
                    "iter": it + 1,
                    "backtrack": 0.0,
                    "n_star_limited": int(len(z)),
                    "star_over_target_p50": float(np.nanmedian(s0 / tgt)),
                    "cell_sum_mm3": float(v0[cells].sum()),
                    "note": "most cells are limited and the weights do not respond (box saturated) ⇒ stop reordering",
                }
            )
            break
        w_prev = w.copy()
        accepted, bt = (False, 0.0)
        for t in (1.0, 0.5, 0.25, 0.125):
            w_try = w_prev.copy()
            w_try[cells[z]] += probe_v + t * delta
            v_try = verts_try = cent_try = None
            for _ in range(3):
                v_try, verts_try, cent_try = _tess(w_try)
                dead = np.array(
                    [int(i) for i in cells if verts_try[int(i)] is None], dtype=np.int64
                )
                if not len(dead):
                    break
                w_try[dead] = w_orig[dead]
            miss = int(sum((verts_try[int(i)] is None for i in cells)))
            zero = int((v_try[cells] <= 0).sum())
            ok = bool(miss <= base_miss and zero <= base_zero)
            if ok:
                w, v0, verts0, cent0 = (w_try, v_try, verts_try, cent_try)
                bt = float(t)
                accepted = True
                break
        if not accepted:
            hist.append(
                {
                    "iter": it + 1,
                    "backtrack": 0.0,
                    "n_star_limited": int(len(z)),
                    "star_over_target_p50": float(np.nanmedian(s0 / tgt)),
                    "cell_sum_mm3": float(v0[cells].sum()),
                    "note": "line search reverted every step (each level produced degenerate cells) ⇒ keep the previous weights",
                }
            )
            break
        s0 = _star(verts0, cent0, cells, None)
        z = np.flatnonzero(np.isfinite(s0) & (s0 < tgt / max(float(kappa), 1e-06)))
        hist.append(
            {
                "iter": it + 1,
                "backtrack": bt,
                "n_star_limited": int(len(z)),
                "star_over_target_p50": float(np.nanmedian(s0 / tgt)),
                "cell_sum_mm3": float(v0[cells].sum()),
                "weight_delta_sum_mm2": float(
                    (w - np.asarray(weights, float))[cells].sum()
                ),
            }
        )
        _log(
            f"  room-margin reorder round {it + 1}: {len(z)} star-limited, star/material median {np.nanmedian(s0 / tgt):.3f}, Σcell {v0[cells].sum():.1f} mm³"
        )
    return (
        w,
        {
            "kappa": float(kappa),
            "n_star_limited": int(len(z)),
            "history": hist,
            "star_over_cell": ratio,
            "n_input": int(len(cells)),
            "note": "delivered rooms are another Laguerre partition of the same points (cells stay disjoint ⇒ zero overlap preserved); the solver result.npz target book is unchanged",
        },
    )


def _recover_volume(
    tex,
    r_shape: np.ndarray,
    room: np.ndarray,
    vol_t: float,
    volume_tol: float,
    iters: int = 24,
) -> tuple[np.ndarray | None, float]:
    r_shape = np.asarray(r_shape, float)
    room = np.asarray(room, float)
    slack = room - r_shape
    if not np.any(slack > 0):
        return (None, 0.0)

    def _vol(t: float) -> float:
        return float(tex.vol_area((r_shape + t * slack)[:, None])[0][0])

    if _vol(1.0) < vol_t * (1.0 - float(volume_tol)):
        return (None, 0.0)
    lo, hi = (0.0, 1.0)
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if _vol(mid) < vol_t:
            lo = mid
        else:
            hi = mid
    return (r_shape + hi * slack, _vol(hi))


def escape_planes(groups, anchor: np.ndarray):
    n_out: list[np.ndarray] = []
    d_out: list[float] = []
    for nj, dj, _wv in groups:
        viol = nj @ anchor - dj
        k = int(np.argmax(viol))
        if viol[k] <= 1e-12:
            continue
        n_out.append(nj[k])
        d_out.append(float(dj[k]))
    if not n_out:
        return None
    return (np.asarray(n_out, float), np.asarray(d_out, float))


def cell_meets_body(
    hull_n: np.ndarray,
    hull_d: np.ndarray,
    nj: np.ndarray,
    dj: np.ndarray,
    *,
    tol: float = 1e-12,
    body_wv: np.ndarray | None = None,
    cell_verts: np.ndarray | None = None,
) -> bool:
    if cell_verts is not None and len(np.asarray(cell_verts)):
        cv = np.asarray(cell_verts, float)
        if bool(
            (cv @ np.asarray(nj, float).T - np.asarray(dj, float)).min(axis=0).max()
            > 0.0
        ):
            return False
    if body_wv is not None and len(np.asarray(body_wv)):
        wv = np.asarray(body_wv, float)
        lo, hi = (wv.min(axis=0), wv.max(axis=0))
        hn = np.asarray(hull_n, float)
        hd = np.asarray(hull_d, float)
        if len(hn):
            mn = np.where(hn >= 0.0, hn * lo, hn * hi).sum(axis=1)
            if bool(np.any(mn > hd)):
                return False
    from scipy.optimize import linprog

    a = np.vstack([np.asarray(hull_n, float), np.asarray(nj, float)])
    b = np.concatenate([np.asarray(hull_d, float), np.asarray(dj, float)])
    res = linprog(
        c=[0.0, 0.0, 0.0, -1.0],
        A_ub=np.hstack([a, np.ones((len(a), 1))]),
        b_ub=b,
        bounds=[(None, None)] * 4,
        method="highs",
    )
    return bool(res.status == 0 and np.isfinite(res.x[3]) and (float(res.x[3]) > tol))


def best_escape_planes(
    groups,
    anchor: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    base: np.ndarray,
    *,
    top: int = 3,
    cell_hull=None,
    cell_verts=None,
):
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    cur = np.asarray(base, float)
    ne: list[np.ndarray] = []
    de: list[float] = []
    for nj, dj, wv in groups:
        if cell_hull is not None and (
            not cell_meets_body(
                cell_hull[0], cell_hull[1], nj, dj, body_wv=wv, cell_verts=cell_verts
            )
        ):
            continue
        viol = nj @ anchor - dj
        cand = np.flatnonzero(viol > 1e-12)
        if not len(cand):
            continue
        cand = cand[np.argsort(-viol[cand])[: max(int(top), 1)]]
        best = None
        for k in cand:
            t = convex_piece_radial(d, anchor, (nj[k][None, :], np.atleast_1d(dj[k])))
            v = np.minimum(cur, t)
            vol = float(star_volumes(v[None, :], d, f)[0])
            if best is None or vol > best[0]:
                best = (vol, int(k), v)
        if best is None:
            continue
        ne.append(nj[best[1]])
        de.append(float(dj[best[1]]))
        cur = best[2]
    if not ne:
        return None
    return (np.asarray(ne, float), np.asarray(de, float))


def piece_ratio(
    rooms: FineRooms,
    *,
    free_volume: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    sphere_faces: np.ndarray | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, dict]:
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    fv = np.asarray(free_volume, float)
    n = len(fv)
    ratio = np.ones(n)
    star = np.empty(n)
    og = rooms.obs_groups
    t0 = time.time()
    n_piece = 0
    for cell in range(n):
        _verts, _fh, normals, offsets = rooms.hull(cell)
        base = rooms.radial(cell, d)
        if og is not None and og[cell] is not None:
            planes = best_escape_planes(
                og[cell],
                np.asarray(rooms.centroid[cell], float),
                d,
                sphere_faces,
                base,
                cell_hull=(normals, offsets),
                cell_verts=_verts,
            )
            if planes is not None:
                np.minimum(
                    base,
                    convex_piece_radial(
                        d, np.asarray(rooms.centroid[cell], float), planes
                    ),
                    out=base,
                )
                n_piece += 1
        v = float(star_volumes(base[None, :], d, f)[0])
        star[cell] = v
        denom = fv[cell] if fv[cell] > 0.0 else v
        if denom > 0.0:
            ratio[cell] = min(1.0, v / denom)
    report = {
        "n_cells": int(n),
        "n_with_piece": int(n_piece),
        "ratio_p01": float(np.percentile(ratio, 1)),
        "ratio_p50": float(np.median(ratio)),
        "ratio_min": float(ratio.min()),
        "wall_s": time.time() - t0,
        "note": "ratio = V_piece / free_volume on the diagram it was measured on; multiply by the target caliber before comparing with floor",
    }
    if log is not None:
        log(
            f"  piece ratio: p01 {report['ratio_p01']:.4f} / p50 {report['ratio_p50']:.4f} / min {report['ratio_min']:.4f} ({n_piece} pieces) {report['wall_s']:.0f}s"
        )
    return (ratio, star, report)


def convex_piece_radial(dirs: np.ndarray, anchor: np.ndarray, planes) -> np.ndarray:
    ne, de = planes
    gap = ne @ anchor - de
    nu = np.asarray(dirs, float) @ ne.T
    ok = nu < -1e-12
    t = np.where(ok, gap[None, :] / np.where(ok, -nu, 1.0), np.inf)
    return t.min(axis=1)


def escape_candidates(
    nj: np.ndarray, dj: np.ndarray, wv: np.ndarray, anchor: np.ndarray, top: int = 8
) -> np.ndarray:
    viol = nj @ anchor - dj
    idx = np.flatnonzero(viol > 1e-12)
    if idx.size == 0:
        return np.zeros((0, 3))
    idx = idx[np.argsort(-viol[idx])[: max(int(top), 1)]]
    e: list[np.ndarray] = [nj[i] for i in idx]
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            v = nj[idx[a]] + nj[idx[b]]
            n = float(np.linalg.norm(v))
            if n > 1e-12:
                e.append(v / n)
    v = nj[idx].sum(axis=0)
    n = float(np.linalg.norm(v))
    if n > 1e-12:
        e.append(v / n)
    return np.asarray(e, float)


def place_avoiding_bodies(
    points: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    groups,
    *,
    anchor: np.ndarray,
    film: float | None,
    rotations: np.ndarray | None,
    max_rounds: int = 4,
):
    tol = 1e-06
    cand = [escape_candidates(nj, dj, wv, anchor) for nj, dj, wv in groups]
    rows: dict[int, tuple[np.ndarray, float]] = {}
    pl = None
    for _ in range(max(int(max_rounds), 1)):
        if rows:
            esc_n = np.stack([v[0] for v in rows.values()])
            esc_d = np.asarray([v[1] for v in rows.values()], float)
        else:
            esc_n, esc_d = (np.zeros((0, 3)), np.zeros(0))
        pl = best_placement(
            points,
            normals,
            offsets,
            anchor=anchor,
            film=film,
            rotations=rotations,
            escape_normals=esc_n,
            escape_offsets=esc_d,
        )
        if not np.isfinite(pl.scale):
            return (pl, len(rows), False)
        world = pl.scale * points @ pl.rotation.T + anchor + pl.shift
        bad = False
        stalled = False
        for j, (_nj, _dj, wv) in enumerate(groups):
            e = cand[j]
            if len(e) == 0:
                bad = True
                continue
            gap = (world @ e.T).min(axis=0) - (wv @ e.T).max(axis=0)
            if gap.max() >= -tol:
                continue
            bad = True
            k = int(gap.argmax())
            if j in rows and np.array_equal(rows[j][0], e[k]):
                stalled = True
            else:
                rows[j] = (e[k], float((wv @ e[k]).max()))
        if not bad:
            return (pl, len(rows), True)
        if stalled:
            return (pl, len(rows), False)
    return (pl, len(rows), False)


def cell_star_radial(
    normals: np.ndarray, offsets: np.ndarray, dirs: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    o = np.asarray(origin, float)
    d = np.asarray(dirs, float)
    dot = d @ np.asarray(normals, float).T
    ok = dot > 1e-12
    t = np.where(
        ok,
        (np.asarray(offsets, float) - np.asarray(normals, float) @ o)[None, :]
        / np.where(ok, dot, 1.0),
        np.inf,
    )
    return t.min(axis=1)


def cell_halfspace_residual(
    verts: np.ndarray, normals: np.ndarray, offsets: np.ndarray, pts: np.ndarray
) -> float:
    return float(
        (
            np.asarray(pts, float) @ np.asarray(normals, float).T
            - np.asarray(offsets, float)
        ).max()
    )


def free_cell_anchor(verts: np.ndarray, groups) -> np.ndarray | None:
    vv = np.asarray(verts, float)
    en, ed = ([], [])
    for nj, dj, _wv in groups:
        g = vv @ np.asarray(nj, float).T - np.asarray(dj, float)[None, :]
        gmax = g.max(axis=0)
        if float(gmax.max()) <= 0.0:
            return None
        k = int(np.argmax(gmax))
        en.append(-np.asarray(nj, float)[k])
        ed.append(-float(np.asarray(dj, float)[k]))
    if not en:
        return None
    _inter, x0, margin = clip_cell_by_halfspaces(
        vv, np.asarray(en, float), np.asarray(ed, float)
    )
    return x0 if float(margin) > 1e-09 else None


def body_clearance_mm(world: np.ndarray, groups) -> float:
    worst = np.inf
    for nj, dj, _wv in groups:
        f = np.asarray(world, float) @ np.asarray(nj, float).T - np.asarray(dj, float)
        worst = min(worst, float(f.max(axis=1).min()))
    return worst


def legal_free_anchors(rooms: FineRooms, cell: int, extra=(None,)) -> list[np.ndarray]:
    verts, _fh, nrm, off = rooms.hull(cell)
    vv = np.asarray(verts, float)
    groups = (
        []
        if rooms.obs_groups is None or rooms.obs_groups[cell] is None
        else list(rooms.obs_groups[cell])
    )
    out: list[np.ndarray] = []
    seen: list[np.ndarray] = []

    def _push(o) -> None:
        if o is None:
            return
        oo = np.asarray(o, float)
        if cell_halfspace_residual(vv, nrm, off, oo[None, :]) > CONTAINMENT_TOL_MM:
            return
        if groups and body_clearance_mm(oo[None, :], groups) <= 0.0:
            return
        for s in seen:
            if float(np.linalg.norm(s - oo)) <= 1e-09:
                return
        seen.append(oo)
        out.append(oo)

    for o in extra:
        _push(o)
    _push(rooms.centroid[cell])
    if groups:
        _push(free_cell_anchor(vv, groups))
    return out


def _scale_radial_to_target(
    r: np.ndarray, vol_t: float, dirs: np.ndarray, faces: np.ndarray
):
    if not np.all(np.isfinite(r)) or float(np.max(r)) <= 0.0:
        return None
    v_room = float(star_volumes(r[None, :], dirs, faces)[0])
    if v_room < float(vol_t) * (1.0 - 1e-12):
        return None
    rr = np.asarray(r, float) * (float(vol_t) / v_room) ** (1.0 / 3.0)
    v_out = float(star_volumes(rr[None, :], dirs, faces)[0])
    for _ in range(3):
        if abs(v_out / float(vol_t) - 1.0) <= 1e-13:
            break
        rr *= (float(vol_t) / v_out) ** (1.0 / 3.0)
        v_out = float(star_volumes(rr[None, :], dirs, faces)[0])
    return (rr, v_out)


_HALTON_CACHE: tuple[np.ndarray, int] | None = None


def _halton_points(n: int) -> np.ndarray:
    global _HALTON_CACHE
    if _HALTON_CACHE is None or _HALTON_CACHE[1] < int(n):
        from scipy.stats import qmc

        m = max(int(n), 256)
        _HALTON_CACHE = (
            np.asarray(qmc.Halton(d=3, scramble=False).random(m), float),
            m,
        )
    return _HALTON_CACHE[0][: int(n)]


def multi_start_anchors(rooms: FineRooms, cell: int, n: int = 256) -> list[np.ndarray]:
    verts, _fh, nrm, off = rooms.hull(cell)
    vv = np.asarray(verts, float)
    groups = (
        []
        if rooms.obs_groups is None or rooms.obs_groups[cell] is None
        else list(rooms.obs_groups[cell])
    )
    lo, hi = (vv.min(axis=0), vv.max(axis=0))
    out: list[np.ndarray] = []
    for p in lo + _halton_points(int(n)) * (hi - lo):
        if (
            float((p @ np.asarray(nrm, float).T - np.asarray(off, float)).max())
            > CONTAINMENT_TOL_MM
        ):
            continue
        if groups and body_clearance_mm(p[None, :], groups) <= 0.0:
            continue
        out.append(p)
    return out


def fallback_body_from_room(
    rooms: FineRooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    vol_t: float,
    anchor: np.ndarray | None = None,
    *,
    search_anchors: bool = True,
    anchor_iters: int = 4,
    anchor_samples: int = 256,
) -> tuple[np.ndarray | None, np.ndarray, dict]:
    base = {"target_mm3": float(vol_t), "source": "star"}
    o0 = (
        np.asarray(rooms.centroid[cell], float)
        if anchor is None
        else np.asarray(anchor, float)
    )
    cands = [o0]
    if search_anchors:
        cands = legal_free_anchors(rooms, cell, extra=(o0,))
        if not cands:
            cands = [o0]
    best_r, best_o, best_v = (None, o0, -np.inf)
    for o in cands:
        r = np.asarray(rooms.radial(cell, dirs, o), float)
        if not np.all(np.isfinite(r)) or float(r.max()) <= 0.0:
            continue
        v = float(star_volumes(r[None, :], dirs, faces)[0])
        if v > best_v:
            best_r, best_o, best_v = (r, o, v)
    if (
        search_anchors
        and int(anchor_samples) > 0
        and (best_v < float(vol_t) * (1.0 - 1e-12))
    ):
        for o in multi_start_anchors(rooms, cell, int(anchor_samples)):
            r = np.asarray(rooms.radial(cell, dirs, o), float)
            if not np.all(np.isfinite(r)) or float(r.max()) <= 0.0:
                continue
            v = float(star_volumes(r[None, :], dirs, faces)[0])
            if v > best_v:
                best_r, best_o, best_v = (r, o, v)
    if best_r is not None and search_anchors and (int(anchor_iters) > 0):
        a2, v2, _v0 = refine_room_anchor(
            rooms, cell, dirs, faces, iters=int(anchor_iters), start=best_o
        )
        if float(v2) > best_v:
            best_r, best_o, best_v = (
                np.asarray(rooms.radial(cell, dirs, a2), float),
                a2,
                float(v2),
            )
    if best_r is None or best_v <= 0.0:
        return (None, o0, {"status": "no_free_domain", "free_volume_mm3": 0.0, **base})
    got = _scale_radial_to_target(best_r, vol_t, dirs, faces)
    if got is None:
        return (
            None,
            best_o,
            {
                "status": "geometry_short",
                "free_volume_mm3": best_v,
                "anchor_kind": _anchor_kind(o0, best_o),
                **base,
            },
        )
    rr, v_out = got
    return (
        rr,
        best_o,
        {
            "status": "ok",
            "free_volume_mm3": best_v,
            "volume_mm3": v_out,
            "scale": float(np.max(rr) / max(float(np.max(best_r)), 1e-30)),
            "anchor_kind": _anchor_kind(o0, best_o),
            "n_anchor_candidates": len(cands),
            **base,
        },
    )


def _anchor_kind(o0: np.ndarray, o: np.ndarray) -> str:
    return (
        "given"
        if float(np.linalg.norm(np.asarray(o0, float) - np.asarray(o, float))) <= 1e-09
        else "searched"
    )


def _room_halfspaces(rooms, cell: int) -> tuple[np.ndarray, np.ndarray]:
    _, _, n, d = rooms.hull(int(cell))
    ns: list[np.ndarray] = [np.asarray(n, float)]
    ds: list[np.ndarray] = [np.asarray(d, float)]
    groups = rooms.obs_groups[int(cell)] if rooms.obs_groups is not None else None
    if groups:
        for nj, dj, _wv in groups:
            ns.append(np.asarray(nj, float))
            ds.append(np.asarray(dj, float))
    return (np.vstack(ns), np.concatenate(ds))


def fallback_body_from_cell(
    rooms: FineRooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    vol_t: float,
    anchor: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray, float, dict]:
    verts, _fh, normals, offsets = rooms.hull(cell)
    nrm, off = (np.asarray(normals, float), np.asarray(offsets, float))
    d = np.asarray(dirs, float)
    base = {"source": "cell", "target_mm3": float(vol_t)}
    eye, inf_res = (np.eye(3), np.inf)
    groups = (
        []
        if rooms.obs_groups is None or rooms.obs_groups[cell] is None
        else list(rooms.obs_groups[cell])
    )
    o0 = (
        np.asarray(rooms.centroid[cell], float)
        if anchor is None
        else np.asarray(anchor, float)
    )
    cands = legal_free_anchors(rooms, cell, extra=(o0,)) or [o0]
    best_clear, best_o, best_res, saw_room = (-np.inf, o0, inf_res, False)
    for o in cands:
        r = cell_star_radial(nrm, off, dirs, o)
        if not np.all(np.isfinite(r)) or float(r.max()) <= 0.0:
            continue
        v_room = float(star_volumes(r[None, :], dirs, faces)[0])
        if v_room < float(vol_t) * (1.0 - 1e-12):
            continue
        saw_room = True
        got = _scale_radial_to_target(r, vol_t, dirs, faces)
        if got is None:
            continue
        rr, v_out = got
        world = rr[:, None] * d + o
        resid = cell_halfspace_residual(verts, nrm, off, world)
        if resid > CONTAINMENT_TOL_MM:
            continue
        clear = (
            float("inf")
            if not groups
            else body_clearance_mm(np.vstack([world, o[None, :]]), groups)
        )
        info = {
            "status": "ok",
            "free_volume_mm3": v_room,
            "volume_mm3": v_out,
            "scale": float(rr.max() / max(float(r.max()), 1e-30)),
            "cell_residual_mm": resid,
            "obstacle_clearance_min_mm": clear,
            **base,
        }
        if clear >= 0.0:
            return (rr, o, eye, float(resid), info)
        if clear > best_clear:
            best_clear, best_o, best_res = (clear, o, float(resid))
    if not saw_room:
        return (
            None,
            o0,
            eye,
            inf_res,
            {
                "status": "geometry_short",
                "reason": "cell_radial_short",
                "free_volume_mm3": 0.0,
                **base,
            },
        )
    return (
        None,
        best_o,
        eye,
        best_res,
        {
            "status": "geometry_short",
            "reason": "obstacle_intrusion",
            "obstacle_clearance_min_mm": -np.inf
            if not np.isfinite(best_clear)
            else float(best_clear),
            **base,
        },
    )


def wants_vertex_replacement(
    current_aspect: float,
    aspect_max: float,
    form_err_now: float,
    form_err_trigger: float,
) -> bool:
    aspect_hit = bool(
        np.isfinite(current_aspect) and current_aspect > float(aspect_max)
    )
    err_hit = bool(
        float(form_err_trigger) > 0.0 and float(form_err_now) > float(form_err_trigger)
    )
    return aspect_hit or err_hit


def vertex_replacement_improves(
    form_err_cand: float, form_err_now: float, tol: float = 1e-06
) -> bool:
    return bool(float(form_err_cand) <= float(form_err_now) + float(tol))


def envelope_vertex_contact_fraction(radii: np.ndarray, envelope: np.ndarray) -> float:
    radii = np.asarray(radii, float)
    touch = radii >= np.asarray(envelope, float) * (1.0 - 1e-09)
    return float(touch.mean())


def facet_parallel_area_fraction(
    radii: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    origin: np.ndarray,
    r_eq: float,
    *,
    angle_deg: float = 5.0,
    dist_rel: float = 0.005,
) -> float:
    radii = np.asarray(radii, float)
    pts = radii[:, None] * np.asarray(dirs, float) + np.asarray(origin, float)
    tri = pts[np.asarray(faces, np.int64)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    total = float(area.sum())
    if total <= 0.0:
        return 0.0
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    c = tri.mean(axis=1)
    normals = np.asarray(normals, float)
    parallel = np.abs(n @ normals.T) > np.cos(np.deg2rad(float(angle_deg)))
    dist = np.abs(normals @ c.T - np.asarray(offsets, float)[:, None])
    on_plane = (dist < float(dist_rel) * max(float(r_eq), 1e-30)).any(axis=0)
    return float(area[parallel.any(axis=1) & on_plane].sum() / total)


def vertex_scaled_free_body(
    rooms: FineRooms,
    cell: int,
    dirs: np.ndarray,
    faces: np.ndarray,
    vol_t: float,
    target_e: float,
    target_f: float,
    *,
    anchor_samples: int = 64,
    form_mode: str = "compose",
    frame_mode: str = "cell",
    frame_bank: int = 24,
    lambda_frac: float = 1.0,
) -> tuple[np.ndarray | None, np.ndarray, float, dict]:
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    target = float(vol_t)
    if not np.isfinite(target) or target <= 0.0:
        return (
            None,
            np.asarray(rooms.centroid[cell], float),
            0.0,
            {"status": "bad_target"},
        )
    _iso, anchor, anchor_info = fallback_body_from_room(
        rooms,
        int(cell),
        d,
        f,
        target,
        search_anchors=True,
        anchor_samples=max(int(anchor_samples), 0),
    )
    if _iso is None:
        _cell_r, _cell_o, _cell_rot, _cell_res, _cell_info = fallback_body_from_cell(
            rooms, int(cell), d, f, target, anchor
        )
        if _cell_r is not None:
            return (
                np.asarray(_cell_r, float),
                np.asarray(_cell_o, float),
                0.0,
                {
                    "status": "ok",
                    "source": "cell",
                    "anchor_info": anchor_info,
                    **_cell_info,
                },
            )
        return (
            None,
            np.asarray(anchor, float),
            0.0,
            {"status": "geometry_short", "anchor_info": anchor_info},
        )
    base = np.asarray(rooms.radial(int(cell), d, np.asarray(anchor, float)), float)
    if not np.all(np.isfinite(base)) or float(base.max(initial=0.0)) <= 0.0:
        return (
            None,
            np.asarray(anchor, float),
            0.0,
            {"status": "no_free_domain", "anchor_info": anchor_info},
        )
    base_v = float(star_volumes(base[None, :], d, f)[0])
    if not np.isfinite(base_v) or base_v < target * (1.0 - 1e-09):
        return (
            None,
            np.asarray(anchor, float),
            0.0,
            {
                "status": "geometry_short",
                "free_vertex_volume_mm3": base_v,
                "anchor_info": anchor_info,
            },
        )
    rot = cell_frame(rooms.hull(int(cell))[0])
    e_t, f_t = (max(float(target_e), 1.0), max(float(target_f), 1.0))

    def logs_of(e_app: float, f_app: float) -> np.ndarray:
        le, lf = (np.log(max(float(e_app), 1e-06)), np.log(max(float(f_app), 1e-06)))
        return np.array(
            [(2.0 * le + lf) / 3.0, (-le + lf) / 3.0, (-le - 2.0 * lf) / 3.0]
        )

    def build(lam: float, logs: np.ndarray, rot: np.ndarray):
        u_local = d @ rot
        anis = np.linalg.norm(u_local * np.exp(float(lam) * logs)[None, :], axis=1)
        raw = base * anis
        raw_v = float(star_volumes(raw[None, :], d, f)[0])
        if not np.isfinite(raw_v) or raw_v <= 0.0:
            return None
        scale = (target / raw_v) ** (1.0 / 3.0)
        radii = raw * scale
        if scale > 1.0 + 1e-08 or np.any(radii > base * (1.0 + 1e-08)):
            return None
        return (radii, float(scale), raw_v)

    def feasible_lambda(logs: np.ndarray, rot: np.ndarray) -> float | None:
        best = None
        for lam in np.linspace(1.0, 0.0, 21):
            got = build(float(lam), logs, rot)
            if got is not None:
                best = (float(lam), got)
                break
        if best is None:
            return None
        lo = best[0]
        hi = min(1.0, lo + 0.05)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            got = build(mid, logs, rot)
            if got is None:
                hi = mid
            else:
                lo = mid
                best = (mid, got)
        return float(best[0])

    def wall_contact_fraction(radii_body: np.ndarray) -> float:
        _verts, _faces, hull_n, hull_d = rooms.hull(int(cell))
        r_eq = (
            3.0
            * float(star_volumes(np.asarray(radii_body, float)[None, :], d, f)[0])
            / (4.0 * np.pi)
        ) ** (1.0 / 3.0)
        return facet_parallel_area_fraction(
            radii_body, d, f, hull_n, hull_d, np.asarray(anchor, float), r_eq
        )

    logs_use = logs_of(e_t, f_t)
    rot_use = rot
    fit_info: dict = {"form_mode": str(form_mode)}
    if str(form_mode) == "fit":
        from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

        def fit_exponents(rot_c: np.ndarray, span: float, grid: int, rounds: int):

            def score(e_app: float, f_app: float):
                logs = logs_of(e_app, f_app)
                lam = feasible_lambda(logs, rot_c)
                if lam is None:
                    return (float("inf"), logs, None, None)
                got = build(lam, logs, rot_c)
                if got is None:
                    return (float("inf"), logs, None, None)
                e_m, f_m = compute_target_form_ratios(
                    np.asarray(got[0], float)[:, None] * d, f
                )
                err = abs(np.log(max(e_m, 1e-09) / e_t)) + abs(
                    np.log(max(f_m, 1e-09) / f_t)
                )
                return (float(err), logs, float(lam), (float(e_m), float(f_m)))

            def candidate(e_app: float, f_app: float):
                err, logs, lam, measured = score(e_app, f_app)
                return (err, logs, lam, measured, float(e_app), float(f_app))

            best_c = candidate(e_t, f_t)
            for le in np.linspace(-span, span, grid):
                for lf in np.linspace(-span, span, grid):
                    cand = candidate(float(np.exp(le)), float(np.exp(lf)))
                    if np.isfinite(cand[0]) and cand[0] < best_c[0]:
                        best_c = cand
            step = span / 4.0
            for _ in range(rounds):
                le0, lf0 = (np.log(best_c[4]), np.log(best_c[5]))
                for le in (le0 - step, le0, le0 + step):
                    for lf in (lf0 - step, lf0, lf0 + step):
                        cand = candidate(float(np.exp(le)), float(np.exp(lf)))
                        if np.isfinite(cand[0]) and cand[0] < best_c[0]:
                            best_c = cand
                step *= 0.5
            return best_c

        span = 0.7
        if str(frame_mode) == "fit":
            rng = np.random.default_rng((int(cell) + 1) * 2654435761 % 2**32)
            bank = [rot]
            while len(bank) < int(frame_bank):
                q, r_qr = np.linalg.qr(rng.normal(size=(3, 3)))
                q = q * np.sign(np.diag(r_qr))
                if np.linalg.det(q) < 0.0:
                    q[:, 0] *= -1.0
                bank.append(q)
            coarse = None
            rot_best = rot
            for rot_c in bank:
                cand = fit_exponents(rot_c, span, 3, 1)
                if np.isfinite(cand[0]) and (coarse is None or cand[0] < coarse[0]):
                    coarse, rot_best = (cand, rot_c)
            best = fit_exponents(rot, span, 5, 3)
            if coarse is not None:
                refined = fit_exponents(rot_best, span, 5, 3)
                if np.isfinite(refined[0]) and refined[0] < best[0]:
                    best = refined
                    rot_use = rot_best
        else:
            best = fit_exponents(rot_use, span, 5, 3)
        if best is not None and best[1] is not None:
            logs_use = best[1]
            compose_err = fit_exponents(rot, span, 1, 0)
            fit_info = {
                "form_mode": "fit",
                "form_frame": str(frame_mode),
                "form_err_compose": float(compose_err[0])
                if np.isfinite(compose_err[0])
                else None,
                "form_err_fit": float(best[0]) if np.isfinite(best[0]) else None,
                "form_applied_e": float(best[4]),
                "form_applied_f": float(best[5]),
                "form_measured_e": None if best[3] is None else float(best[3][0]),
                "form_measured_f": None if best[3] is None else float(best[3][1]),
                "form_frame_axis": [float(x) for x in np.asarray(rot_use, float)[:, 0]],
            }
    lam = feasible_lambda(logs_use, rot_use)
    if lam is not None and float(lambda_frac) < 1.0:
        cap_lam = max(0.0, float(lambda_frac)) * float(lam)
        if build(cap_lam, logs_use, rot_use) is not None:
            lam = cap_lam
    if lam is None:
        return (
            None,
            np.asarray(anchor, float),
            0.0,
            {
                "status": "geometry_short",
                "free_vertex_volume_mm3": base_v,
                "anchor_info": anchor_info,
                **fit_info,
            },
        )
    got = build(lam, logs_use, rot_use)
    if got is None:
        return (
            None,
            np.asarray(anchor, float),
            0.0,
            {
                "status": "geometry_short",
                "free_vertex_volume_mm3": base_v,
                "anchor_info": anchor_info,
                **fit_info,
            },
        )
    radii, scale, raw_v = got
    return (
        np.asarray(radii, float),
        np.asarray(anchor, float),
        float(lam),
        {
            "status": "ok",
            "source": "free_vertex",
            "free_vertex_volume_mm3": base_v,
            "raw_vertex_volume_mm3": raw_v,
            "scale": scale,
            "anchor_info": anchor_info,
            "wall_contact_area_frac": wall_contact_fraction(np.asarray(radii, float)),
            "envelope_vertex_contact_frac": envelope_vertex_contact_fraction(
                np.asarray(radii, float), base
            ),
            **fit_info,
        },
    )


def native_eligibility(
    n_vertices: int, d_eq_mm: float, min_vertices: int, min_diameter_mm: float
) -> str | None:
    if (
        int(min_vertices) > 0
        and int(n_vertices) < int(min_vertices)
        and (float(d_eq_mm) < float(min_diameter_mm))
    ):
        return "small_faceted_native"
    return None


def _deliver_range(ks: list[int], w: dict) -> dict:
    from laguerre_core.free_domain._affine_polytope import cell_affine_polytope_body
    from laguerre_core.free_domain._in_cell_shape import build_in_cell_body
    from laguerre_core.free_domain._wall_envelope import wall_filling_body
    from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

    rooms, tex, dirs = (w["rooms"], w["tex"], w["dirs"])

    def _form_of(radii_body: np.ndarray) -> tuple[float, float]:
        e, f = compute_target_form_ratios(
            np.asarray(radii_body, float)[:, None] * dirs, tex.faces
        )
        return (float(e), float(f))

    bank, seed = (w["bank"], w["seed"])
    cell_of, targets = (w["cell_of"], w["targets"])
    elo, fla, psi_t = (w["elongation"], w["flatness"], w["sphericity"])
    film_mm, volume_tol, aspect_warn = (w["film_mm"], w["volume_tol"], w["aspect_warn"])
    aspect_max = float(w.get("aspect_max", 3.0))
    vertex_replace = (
        bool(w.get("vertex_replace", True))
        and np.isfinite(aspect_max)
        and (aspect_max > 0.0)
    )
    form_err_trigger = float(w.get("vertex_replace_form_err", 0.15))
    iters, q = (w["iters"], w["q"])
    form_iters, form_tol = (w["form_iters"], w["form_tol"])
    nk = len(ks)
    m = len(dirs)
    rec = {
        "raw_volume": np.full(len(ks), np.nan),
        "fit_attempt": np.full(len(ks), np.nan),
        "form_err": np.full(len(ks), np.nan),
        "base_err": np.full(len(ks), np.nan),
        "shrink_k": np.full(len(ks), np.nan),
        "thin_ratio": np.empty(nk),
        "delivery_arm": np.full(nk, "", dtype="<U20"),
        "placement_shift_mm": np.full(nk, np.nan),
        "placement_scale": np.full(nk, np.nan),
        "fit": np.ones(nk),
        "rotations": np.tile(np.eye(3), (nk, 1, 1)),
        "centroids": np.zeros((nk, 3)),
        "residual": np.zeros(nk),
        "psi": np.zeros(nk),
        "volume": np.zeros(nk),
        "volume_error": np.zeros(nk),
        "refused": np.zeros(nk, bool),
        "refuse_reason": np.full(nk, "", dtype="<U16"),
        "radii": np.zeros((nk, m), np.float32),
        "recovered": np.zeros(nk, bool),
        "fallback": np.zeros(nk, bool),
        "fallback_reason": np.full(nk, "", dtype="<U16"),
        "elongation": np.zeros(nk),
        "flatness": np.zeros(nk),
        "vertex_replaced": np.zeros(nk, bool),
        "vertex_replace_lambda": np.full(nk, np.nan),
        "vertex_replace_source": np.full(nk, "", dtype="<U16"),
        "vertex_replace_form_err": np.full(nk, np.nan),
        "texture_alpha": np.full(nk, np.nan),
        "generation_template": np.full(nk, -1, np.int64),
        "generation_seed": np.full(nk, -1, np.int64),
        "native_eligibility_rejected": np.zeros(nk, bool),
        "native_eligibility_reason": np.full(nk, "", dtype="<U16"),
        "native_meshes": {},
    }
    att_idx: list[int] = []
    att_r: list[np.ndarray] = []
    og = rooms.obs_groups if rooms.obs_groups is not None else None
    sfaces = w.get("sphere_faces")
    if sfaces is None and bool(w.get("fallback", FALLBACK_DEFAULT)):
        sfaces = sphere_faces(dirs)
    vertex_faces = (
        sfaces if sfaces is not None else sphere_faces(dirs) if vertex_replace else None
    )

    def _place(
        pts: np.ndarray,
        cell: int,
        cell_n: np.ndarray,
        cell_d: np.ndarray,
        anchor: np.ndarray,
    ):
        g = None if og is None else og[cell]
        if g is None:
            pl = best_placement(
                pts, cell_n, cell_d, anchor=anchor, film=film_mm, rotations=None
            )
            if not np.isfinite(pl.scale) or pl.scale < 1.0:
                pl = best_placement(
                    pts, cell_n, cell_d, anchor=anchor, film=film_mm, rotations=bank
                )
            return (pl, True)
        pl, _n_add, cert = place_avoiding_bodies(
            pts, cell_n, cell_d, g, anchor=anchor, film=film_mm, rotations=None
        )
        if cert and np.isfinite(pl.scale) and (pl.scale >= 1.0):
            return (pl, True)
        pl2, _n2, cert2 = place_avoiding_bodies(
            pts, cell_n, cell_d, g, anchor=anchor, film=film_mm, rotations=bank
        )
        if (
            cert2
            and np.isfinite(pl2.scale)
            and (not cert or not np.isfinite(pl.scale) or pl2.scale > pl.scale)
        ):
            return (pl2, True)
        return (pl, cert)

    for i, k in enumerate(ks):
        fit = float("nan")
        cell = int(cell_of[k])
        verts, faces_h, normals, offsets = rooms.hull(cell)
        cent = np.asarray(rooms.centroid[cell], float)
        rec["thin_ratio"][i] = rooms.thin_ratio[cell]
        rot_cell = cell_frame(verts)
        vol_t, elo_t, fla_t = (
            float(targets[k]),
            max(float(elo[k]), 1.0),
            max(float(fla[k]), 1.0),
        )
        semi = body_semi_axes(vol_t, elo_t, fla_t)
        base = rooms.radial(cell, dirs)
        if og is not None and og[cell] is not None:
            _planes = best_escape_planes(
                og[cell],
                cent,
                dirs,
                sfaces,
                base,
                cell_hull=(normals, offsets),
                cell_verts=verts,
            )
            if _planes is not None:
                np.minimum(base, convex_piece_radial(dirs, cent, _planes), out=base)
        tgt_ratio = semi / semi.max()
        hull_room = (verts - cent) @ rot_cell
        _cands: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
            (base, hull_room, faces_h)
        ]
        _mode = str(w.get("carve_base") or "room")
        _syn = None
        _sig_max = float(w.get("shape_base_sigma_max") or 0.0)
        _mapped_ok = True
        _measured_base_ref: np.ndarray | None = None
        if _sig_max > 0.0 and _mode in ("shape", "synth+shape"):
            from laguerre_core.free_domain._room_place import max_homothetic

            _loc = np.asarray(normals, float) @ rot_cell
            _h = np.sqrt(((_loc * semi) ** 2).sum(axis=1))
            _sig, _ = max_homothetic(normals, offsets, _h, anchor=np.zeros(3))
            _mapped_ok = bool(np.isfinite(_sig) and _sig < _sig_max)
        if _mode in ("synth", "synth+shape"):
            _syn = synthetic_base(rot_cell, dirs, semi, tex, inflate=SYNTH_BASE_INFLATE)
            _cands = [_syn, (base, hull_room, faces_h)]
            if (
                _mode == "synth+shape"
                and _mapped_ok
                and (
                    rooms.thin_ratio[cell]
                    >= SHAPE_BASE_MIN_RHO / max(elo_t * fla_t, 1e-30)
                )
            ):
                _mapped = shape_mapped_base(
                    verts, cent, rot_cell, dirs, tgt_ratio, base, tex, vol_t
                )
                if _mapped is not None:
                    _cands = [
                        _syn,
                        (_mapped[0], _mapped[1], faces_h),
                        (base, hull_room, faces_h),
                    ]
        if (
            _mode == "shape"
            and _mapped_ok
            and (
                rooms.thin_ratio[cell] >= SHAPE_BASE_MIN_RHO / max(elo_t * fla_t, 1e-30)
            )
        ):
            _mapped = shape_mapped_base(
                verts, cent, rot_cell, dirs, tgt_ratio, base, tex, vol_t
            )
            if _mapped is not None:
                _cands = [(_mapped[0], _mapped[1], faces_h), (base, hull_room, faces_h)]
        elif _mode == "measured":
            _mr = w.get("measured_radii")
            if _mr is not None:
                _rb = np.asarray(_mr[k], float)
                if (
                    _rb.shape[0] == dirs.shape[0]
                    and np.all(np.isfinite(_rb))
                    and (float(_rb.min()) > 0.0)
                ):
                    _vb, _ = tex.vol_area(_rb[:, None])
                    _scale = float(w.get("measured_scale", 1.0))
                    _mb = _rb * (_scale * vol_t / max(float(_vb[0]), 1e-30)) ** (
                        1.0 / 3.0
                    )
                    _measured_base_ref = _mb
                    _cands = [
                        (_mb, np.asarray(_rb, float)[:, None] * dirs, tex.faces),
                        (base, hull_room, faces_h),
                    ]
        elif _mode == "inscribe":
            _ins = shape_inscribed_base(
                verts, cent, rot_cell, dirs, semi, base, tex, vol_t
            )
            if _ins is not None:
                _cands = [_ins, (base, hull_room, faces_h)]
        _arm2_result = None
        _arm2_base: np.ndarray | None = None
        _arm2_native = None
        _wf = None
        if _mode == "in_cell" and w.get("bilateral_basis") is not None:
            _anchor_mode = str(w.get("bilateral_anchor_mode", "off"))
            _arm_ratio = float(w.get("bilateral_arm_ratio", 0.0))
            if _anchor_mode == "wall" and _arm_ratio == 0.0:
                _arm_ratio = 1.6
            _z_mtd = (
                None
                if w.get("mtd_over_r_target") is None
                else float(np.asarray(w["mtd_over_r_target"])[k])
            )
            _z_film = 0.0 if film_mm is None else float(film_mm)
            if bool(w.get("bilateral_native_mesh", False)):
                _arm2_native = cell_affine_polytope_body(
                    rooms,
                    cell,
                    vol_t,
                    elo_t,
                    fla_t,
                    w["bilateral_basis"].spec,
                    seed=int(seed) + k,
                    film_mm=_z_film,
                    mtd_target=_z_mtd,
                    anisotropy_frac=float(w.get("bilateral_anisotropy_frac", 0.8)),
                    form_mode="fit",
                    headroom_search=bool(w.get("bilateral_headroom", True)),
                )
                if _arm2_native is not None:
                    _nv = int(len(np.asarray(_arm2_native[0])))
                    _d_eq = float((6.0 * float(vol_t) / np.pi) ** (1.0 / 3.0))
                    _reason = native_eligibility(
                        _nv,
                        _d_eq,
                        int(w.get("bilateral_native_min_vertices", 24)),
                        float(w.get("bilateral_native_min_diameter_mm", 0.6)),
                    )
                    if _reason is not None:
                        rec["native_eligibility_rejected"][i] = True
                        rec["native_eligibility_reason"][i] = _reason
                        _arm2_native = None
            if _arm2_native is None:
                _z_faces = (
                    vertex_faces if vertex_faces is not None else sphere_faces(dirs)
                )
                _wf = None
                if str(w.get("bilateral_anchor_mode", "off")) == "wall":
                    _wf = wall_filling_body(
                        rooms,
                        cell,
                        dirs,
                        _z_faces,
                        vol_t,
                        elo_t,
                        fla_t,
                        film_mm=0.0,
                        arm_ratio=float(_arm_ratio),
                    )
                _arm2 = (
                    _wf
                    if _wf is not None
                    else build_in_cell_body(
                        rooms,
                        cell,
                        dirs,
                        _z_faces,
                        vol_t,
                        elo_t,
                        fla_t,
                        w["bilateral_basis"].spec,
                        seed=int(seed) + k,
                        basis=w["bilateral_basis"],
                        anisotropy_frac=float(w.get("bilateral_anisotropy_frac", 0.8)),
                        form_mode="wall"
                        if str(w.get("bilateral_anchor_mode", "off")) == "wall"
                        else "fit",
                        film_mm=0.0,
                        mtd_target=_z_mtd,
                        anchor_mode=str(w.get("bilateral_anchor_mode", "off")),
                        anchor_reserve=float(w.get("bilateral_anchor_reserve", 0.02)),
                        anchor_gain_cap=float(w.get("bilateral_anchor_gain_cap", 1.6)),
                        arm_ratio=float(_arm_ratio),
                        texture_closure_mode="isotropic",
                        post_texture_form_fit=False,
                    )
                )
                if _arm2 is not None:
                    _arm2_base = np.asarray(_arm2[0], float)
                    _arm2_info = dict(_arm2[2])
                    _arm2_result = _arm2_info.get("carve_result")
                    if _arm2_result is not None:
                        _cands = [
                            (_arm2_base, hull_room, faces_h),
                            (base, hull_room, faces_h),
                        ]
        _amp_all = w.get("texture_amplitude")
        _mtd_all = w.get("mtd_over_r_target")
        _texture_targeted = (
            _amp_all is not None
            and _mtd_all is not None
            and np.isfinite(float(_amp_all[k]))
            and np.isfinite(float(_mtd_all[k]))
        )
        if _texture_targeted and _mode in ("room", "shape"):
            _syn = synthetic_base(
                rot_cell, dirs, semi, tex, inflate=max(SYNTH_BASE_INFLATE, 1.5)
            )
            _cands = [_syn, *_cands]

        def _preview_admissible(
            points, rot_cell=rot_cell, normals=normals, verts=verts
        ):
            available = np.ptp(verts @ normals.T, axis=0) * 1.1
            aligned = points @ rot_cell.T
            for rotation in (np.eye(3), *bank):
                if np.all(
                    np.ptp(aligned @ rotation.T @ normals.T, axis=0) <= available
                ):
                    return True
            return False

        def _carve_candidate(
            candidate,
            k=k,
            _arm2_result=_arm2_result,
            _arm2_base=_arm2_base,
            rot_cell=rot_cell,
            vol_t=vol_t,
            elo_t=elo_t,
            fla_t=fla_t,
            tgt_ratio=tgt_ratio,
            _texture_targeted=_texture_targeted,
            _mode=_mode,
            _syn=_syn,
            _measured_base_ref=_measured_base_ref,
            _preview_admissible=_preview_admissible,
        ):
            _base, _hull, _hfaces = candidate
            if _arm2_result is not None and _base is _arm2_base:
                _rel2 = tex.target_rel_extents(
                    np.asarray(_arm2_result.radii, np.float32)
                )[0]
                _err2 = float(np.abs(_rel2 / tgt_ratio[None, :] - 1.0).max())
                return (_arm2_result, np.ones(3), _err2, _err2)
            amp_k = w.get("texture_amplitude")
            mtd_k = w.get("mtd_over_r_target")
            if (
                _texture_targeted
                and _mode in ("room", "shape", "synth", "synth+shape")
                and (_base is _syn[0])
            ):
                from laguerre_core.free_domain._joint_texture import JointTextureFit

                if w.get("generative_bank") is not None:
                    ids = w.get("generation_ids")
                    generation_id = k if ids is None else int(ids[k])
                    result = w["generative_bank"].generate(
                        tex,
                        [float(psi_t[k]), elo_t, fla_t, float(mtd_k[k])],
                        vol_t,
                        seed=int(seed) + generation_id,
                        q=float(q),
                        perturbation=float(w.get("generative_perturbation", 0.12)),
                        admissible=_preview_admissible,
                    )
                    if result is None:
                        return (None, np.ones(3), float("inf"), float("inf"))
                    result.body_rotation = rot_cell
                else:
                    result = JointTextureFit(tex, int(seed) + k, float(q)).fit_shape(
                        _base,
                        rot_cell,
                        vol_t,
                        float(psi_t[k]),
                        elo_t,
                        fla_t,
                        float(mtd_k[k]),
                        float(amp_k[k]),
                    )
                form_error = float(
                    np.abs(
                        tex.target_rel_extents(result.radii) / tgt_ratio[None, :] - 1.0
                    ).max()
                )
                base_error = float(
                    np.abs(
                        tex.target_rel_extents(_base[:, None]) / tgt_ratio[None, :]
                        - 1.0
                    ).max()
                )
                return (result, np.ones(3), form_error, base_error)
            return carve_in_cell(
                tex,
                _base,
                _hull,
                _hfaces,
                rot_cell,
                vol_t,
                float(psi_t[k]),
                tgt_ratio,
                seed=int(seed) + k,
                iters=int(iters),
                q=float(q),
                form_iters=1
                if _measured_base_ref is not None and _base is _measured_base_ref
                else int(form_iters),
                form_tol=float(form_tol),
                amplitude=None if amp_k is None else float(amp_k[k]),
                mtd_target=None if mtd_k is None else float(mtd_k[k]),
            )

        def _texture_score(outcome, k=k, elo_t=elo_t, fla_t=fla_t, _mtd_all=_mtd_all):
            result = outcome[0]
            if result is None or not np.any(result.radii) or result.mtd_over_r is None:
                return float("inf")
            rel = tex.target_rel_extents(result.radii)[0]
            return max(
                abs(float(result.sphericity[0]) / float(psi_t[k]) - 1.0),
                abs(float(rel[0] / rel[1]) / elo_t - 1.0),
                abs(float(rel[1] / rel[2]) / fla_t - 1.0),
                abs(float(result.mtd_over_r[0]) - float(_mtd_all[k]))
                / max(float(_mtd_all[k]), 1e-05),
            )

        def _ranked_candidates(
            _texture_targeted=_texture_targeted,
            _mode=_mode,
            _cands=_cands,
            _carve_candidate=_carve_candidate,
            _texture_score=_texture_score,
        ):

            def measured_candidate(candidate):
                from scipy.spatial import QhullError

                try:
                    return _carve_candidate(candidate)
                except QhullError:
                    return (None, np.ones(3), float("inf"), float("inf"))

            if not _texture_targeted or _mode not in (
                "room",
                "shape",
                "synth",
                "synth+shape",
            ):
                for candidate in _cands:
                    yield (candidate, measured_candidate(candidate))
                return
            ranked = []
            first = measured_candidate(_cands[0])
            first_score = _texture_score(first)
            if first_score <= 0.05:
                yield (_cands[0], first)
            else:
                ranked.append((first_score, 0, _cands[0], first))
            for j, candidate in enumerate(_cands[1:], 1):
                outcome = measured_candidate(candidate)
                ranked.append((_texture_score(outcome), j, candidate, outcome))
            for _, _, candidate, outcome in sorted(
                ranked, key=lambda item: (item[0], item[1])
            ):
                yield (candidate, outcome)

        _fail: tuple[str, np.ndarray] | None = None
        for (_base, _hull, _hfaces), (res, _k, _err, _base_err) in _ranked_candidates():
            if _arm2_native is not None:
                _np_pts, _np_faces, _np_anchor, _np_info = _arm2_native
                _np_anchor = np.asarray(_np_anchor, float)
                _np_rel = np.asarray(_np_pts, float) - _np_anchor
                _npl, _ncert = _place(_np_rel, cell, normals, offsets, _np_anchor)
                if (
                    _ncert
                    and np.isfinite(_npl.scale)
                    and (float(_npl.scale) >= 1.0 - MATERIAL_VOLUME_REL_TOL)
                ):
                    from laguerre_core.free_domain._native_fallback import mesh_measure

                    _np_world = (
                        _np_rel @ np.asarray(_npl.rotation, float).T
                        + _np_anchor
                        + np.asarray(_npl.shift, float)
                    )
                    _np_vol, _np_area = mesh_measure(
                        _np_world, np.asarray(_np_faces, np.int64)
                    )
                    rec["radii"][i] = 0.0
                    rec["delivery_arm"][i] = "arm2_native"
                    rec["placement_shift_mm"][i] = float(
                        np.linalg.norm(np.asarray(_npl.shift, float))
                    )
                    rec["placement_scale"][i] = float(_npl.scale)
                    rec["centroids"][i] = _np_world.mean(axis=0)
                    rec["rotations"][i] = np.eye(3)
                    rec["residual"][i] = float(_npl.residual)
                    rec["fit"][i] = float(_npl.scale)
                    rec["volume"][i] = float(_np_vol)
                    rec["volume_error"][i] = float(_np_vol) / vol_t - 1.0
                    rec["psi"][i] = float(
                        (36.0 * np.pi * float(_np_vol) ** 2) ** (1.0 / 3.0)
                        / max(float(_np_area), 1e-30)
                    )
                    rec["elongation"][i], rec["flatness"][i] = (
                        compute_target_form_ratios(
                            np.asarray(_np_world, float),
                            np.asarray(_np_faces, np.int64),
                        )
                    )
                    rec["native_meshes"][i] = (
                        np.asarray(_np_world, float),
                        np.asarray(_np_faces, np.int64),
                    )
                    rec["raw_volume"][i] = float(_np_vol)
                    rec["form_err"][i] = float(_np_info.get("form_err_fit", np.nan))
                    rec["base_err"][i] = float(_np_info.get("form_err_fit", np.nan))
                    rec["shrink_k"][i] = 1.0
                    rec["texture_alpha"][i] = np.nan
                    break
                _arm2_native = None
            if res is None:
                continue
            rec["raw_volume"][i] = float(res.volume[0])
            rec["form_err"][i] = float(_err)
            rec["base_err"][i] = float(_base_err)
            rec["shrink_k"][i] = float(np.min(np.asarray(_k, float)))
            _alpha_fit = getattr(res, "spectral_alpha", None)
            rec["texture_alpha"][i] = (
                np.nan if _alpha_fit is None else float(_alpha_fit[0])
            )
            generation_template = int(getattr(res, "generation_template", -1))
            rec["generation_template"][i] = generation_template
            rec["generation_seed"][i] = int(getattr(res, "generation_seed", -1))
            radii = np.asarray(res.radii[:, 0], float)
            if not radii.any():
                _fail = ("room_empty", np.zeros(m))
                continue
            pts_body = radii[:, None] * dirs
            body_rotation = getattr(res, "body_rotation", None)
            body_rotation = np.eye(3) if body_rotation is None else body_rotation
            placement_points = pts_body @ body_rotation.T
            if (
                _texture_targeted
                and _mode in ("room", "shape", "synth", "synth+shape")
                and (_base is _syn[0])
            ):
                cell_place = best_placement(
                    placement_points,
                    normals,
                    offsets,
                    anchor=cent,
                    film=film_mm,
                    rotations=None,
                )
                required = (vol_t / max(float(res.volume[0]), 1e-30)) ** (1.0 / 3.0)
                if cell_place.scale < required * (1.0 - 1e-09):
                    cell_place = best_placement(
                        placement_points,
                        normals,
                        offsets,
                        anchor=cent,
                        film=film_mm,
                        rotations=bank,
                    )
                if not np.isfinite(cell_place.scale) or cell_place.scale < required * (
                    1.0 - 1e-09
                ):
                    _fail = ("cell_shape_short", radii)
                    continue
            pl, cert = _place(placement_points, cell, normals, offsets, cent)
            if not cert:
                _fail = ("omega_uncert", radii)
                continue
            if not np.isfinite(pl.scale):
                _fail = ("lp_infeasible", radii)
                continue
            fit = float(pl.scale)
            if generation_template >= 0 and fit < 1.0 - 1e-09:
                _fail = ("cell_shape_short", radii)
                continue
            rec["fit"][i] = fit
            rec["rotations"][i] = pl.rotation @ body_rotation
            rec["centroids"][i] = cent + pl.shift
            rec["delivery_arm"][i] = (
                "arm2_wallfill"
                if _wf is not None and _base is _arm2_base
                else "arm2_affine"
                if _base is _arm2_base and _arm2_result is not None
                else "room"
            )
            rec["placement_shift_mm"][i] = float(
                np.linalg.norm(np.asarray(pl.shift, float))
            )
            rec["placement_scale"][i] = float(fit)
            rec["residual"][i] = float(pl.residual)
            rec["psi"][i] = float(res.sphericity[0])
            need = (vol_t / max(float(res.volume[0]), 1e-30)) ** (1.0 / 3.0)
            scale = fit if fit < 1.0 else min(fit, need)
            rec["volume"][i] = float(res.volume[0]) * scale**3
            rec["volume_error"][i] = rec["volume"][i] / vol_t - 1.0
            if (
                rec["volume_error"][i] < -float(volume_tol)
                and w["recovery"]
                and (generation_template < 0)
            ):
                r_rec, v_rec = _recover_volume(tex, radii, _base, vol_t, volume_tol)
                if r_rec is not None:
                    pl2, cert2 = _place(
                        r_rec[:, None] * dirs, cell, normals, offsets, cent
                    )
                    if cert2 and np.isfinite(pl2.scale):
                        sc2 = pl2.scale if pl2.scale < 1.0 else 1.0
                        v2 = v_rec * sc2**3
                        if v2 / vol_t - 1.0 >= -float(volume_tol):
                            radii, fit, scale = (r_rec, float(pl2.scale), sc2)
                            rec["fit"][i] = fit
                            rec["rotations"][i] = pl2.rotation
                            rec["centroids"][i] = cent + pl2.shift
                            rec["residual"][i] = float(pl2.residual)
                            rec["volume"][i] = v2
                            rec["volume_error"][i] = v2 / vol_t - 1.0
                            vv, aa = tex.vol_area((radii * scale)[:, None])
                            rec["psi"][i] = float(
                                np.pi ** (1.0 / 3.0)
                                * (6.0 * vv[0]) ** (2.0 / 3.0)
                                / max(aa[0], 1e-30)
                            )
                            rec["recovered"][i] = True
                            rec["radii"][i] = (radii * scale).astype(np.float32)
                            rec["elongation"][i], rec["flatness"][i] = _form_of(
                                rec["radii"][i]
                            )
                            break
            if rec["volume_error"][i] < -float(volume_tol):
                _fail = (
                    "room_plate"
                    if rooms.thin_ratio[cell] < aspect_warn
                    else "cell_shape_short",
                    (radii * scale).astype(np.float32),
                )
                continue
            rec["radii"][i] = (radii * scale).astype(np.float32)
            rec["fit_attempt"][i] = float(fit)
            rec["elongation"][i], rec["flatness"][i] = _form_of(rec["radii"][i])
            if vertex_replace and vertex_faces is not None and (_mode != "in_cell"):
                rr = np.asarray(rec["radii"][i], float)
                med = float(np.median(rr)) if rr.size else 0.0
                current_aspect = float(rr.max() / med) if med > 0.0 else float("inf")
                e_now, f_now = _form_of(rr)
                form_err_now = max(
                    abs(e_now / max(float(elo_t), 1e-09) - 1.0),
                    abs(f_now / max(float(fla_t), 1e-09) - 1.0),
                )
                if wants_vertex_replacement(
                    current_aspect, aspect_max, form_err_now, form_err_trigger
                ):
                    vr, va, vl, vi = vertex_scaled_free_body(
                        rooms,
                        cell,
                        dirs,
                        vertex_faces,
                        vol_t,
                        elo_t,
                        fla_t,
                        anchor_samples=int(w.get("vertex_replace_anchor_samples", 64)),
                        form_mode=str(w.get("vertex_replace_form_mode", "compose")),
                    )
                    if vr is not None:
                        vpl, vcert = _place(
                            np.asarray(vr)[:, None] * dirs, cell, normals, offsets, va
                        )
                        if (
                            vcert
                            and np.isfinite(vpl.scale)
                            and (float(vpl.scale) >= 1.0)
                        ):
                            vr = np.asarray(vr, float)
                            v_vr = float(
                                star_volumes(vr[None, :], dirs, vertex_faces)[0]
                            )
                            v_scale = (vol_t / max(v_vr, 1e-30)) ** (1.0 / 3.0)
                            cand_e, cand_f = _form_of((vr * v_scale).astype(np.float32))
                            form_err_cand = max(
                                abs(cand_e / max(float(elo_t), 1e-09) - 1.0),
                                abs(cand_f / max(float(fla_t), 1e-09) - 1.0),
                            )
                            if v_scale <= float(
                                vpl.scale
                            ) + MATERIAL_VOLUME_REL_TOL and vertex_replacement_improves(
                                form_err_cand, form_err_now
                            ):
                                vr = vr * v_scale
                                v_vr = float(
                                    star_volumes(vr[None, :], dirs, vertex_faces)[0]
                                )
                                rec["centroids"][i] = np.asarray(va, float) + vpl.shift
                                rec["delivery_arm"][i] = "vertex_replace"
                                rec["placement_shift_mm"][i] = float(
                                    np.linalg.norm(np.asarray(vpl.shift, float))
                                )
                                rec["placement_scale"][i] = float(vpl.scale)
                                rec["rotations"][i] = vpl.rotation
                                rec["fit"][i] = float(vpl.scale)
                                rec["fit_attempt"][i] = float(vpl.scale)
                                rec["residual"][i] = float(vpl.residual)
                                rec["radii"][i] = vr.astype(np.float32)
                                rec["volume"][i] = v_vr
                                rec["volume_error"][i] = v_vr / vol_t - 1.0
                                vv, aa = tex.vol_area(vr[:, None])
                                rec["psi"][i] = float(
                                    np.pi ** (1.0 / 3.0)
                                    * (6.0 * vv[0]) ** (2.0 / 3.0)
                                    / max(aa[0], 1e-30)
                                )
                                rec["vertex_replaced"][i] = True
                                rec["vertex_replace_lambda"][i] = float(vl)
                                rec["vertex_replace_source"][i] = str(
                                    vi.get("source", "free_vertex")
                                )[:15]
                                rec["vertex_replace_form_err"][i] = float(form_err_cand)
                                rec["elongation"][i], rec["flatness"][i] = _form_of(
                                    rec["radii"][i]
                                )
                            else:
                                rec["vertex_replaced"][i] = False
                                rec["volume_error"][i] = rec["volume"][i] / vol_t - 1.0
            if rec["volume_error"][i] < -MATERIAL_VOLUME_REL_TOL:
                _fail = (
                    "room_plate"
                    if rooms.thin_ratio[cell] < aspect_warn
                    else "cell_shape_short",
                    np.asarray(rec["radii"][i], np.float32),
                )
                continue
            break
        else:
            _reason, _att = (
                _fail if _fail is not None else ("cell_shape_short", np.zeros(m))
            )
            if _reason == "omega_uncert" and float(rec["raw_volume"][i]) == 0.0:
                _reason = "room_empty"
            rec["refused"][i] = True
            rec["refuse_reason"][i] = _reason
            rec["fit"][i] = np.nan
            rec["fit_attempt"][i] = float(fit)
            rec["residual"][i] = np.inf
            if _reason in ("room_plate", "cell_shape_short"):
                rec["volume"][i] = 0.0
            if (
                bool(w.get("fallback", FALLBACK_DEFAULT))
                and _reason in FALLBACK_REASONS
            ):
                fb_r, fb_c, fb_i = fallback_body_from_room(
                    rooms, cell, dirs, sfaces, vol_t, cent
                )
                fb_rot, fb_res = (np.eye(3), 0.0)
                if (
                    fb_r is None
                    and fb_i.get("status") == "geometry_short"
                    and bool(w.get("fallback_cell_source", FALLBACK_CELL_SOURCE))
                ):
                    fb_r, fb_c, fb_rot, fb_res, fb_i = fallback_body_from_cell(
                        rooms, cell, dirs, sfaces, vol_t, cent
                    )
                if fb_r is not None:
                    rec["refused"][i] = False
                    rec["fallback"][i] = True
                    rec["fallback_reason"][i] = _reason
                    rec["refuse_reason"][i] = ""
                    rec["radii"][i] = fb_r.astype(np.float32)
                    rec["centroids"][i] = fb_c
                    rec["rotations"][i] = fb_rot
                    rec["residual"][i] = float(fb_res)
                    rec["volume"][i] = float(
                        star_volumes(fb_r[None, :], dirs, sfaces)[0]
                    )
                    rec["volume_error"][i] = rec["volume"][i] / vol_t - 1.0
                    vv, aa = tex.vol_area(fb_r[:, None])
                    rec["psi"][i] = float(
                        np.pi ** (1.0 / 3.0)
                        * (6.0 * vv[0]) ** (2.0 / 3.0)
                        / max(aa[0], 1e-30)
                    )
                elif fb_i.get("status") == "geometry_short":
                    rec["refuse_reason"][i] = "geometry_short"
            if rec["refused"][i]:
                if _reason in ("room_plate", "cell_shape_short"):
                    rec["volume"][i] = 0.0
                att_idx.append(i)
                att_r.append(
                    np.asarray(_att if _att is not None else np.zeros(m), np.float32)
                )
        if i not in rec["native_meshes"]:
            rec["elongation"][i], rec["flatness"][i] = _form_of(rec["radii"][i])
        if rec["fallback"][i] or rec["refused"][i] or rec["vertex_replaced"][i]:
            rec["texture_alpha"][i] = np.nan
        if (
            rec["fallback"][i]
            or rec["refused"][i]
            or rec["vertex_replaced"][i]
            or rec["recovered"][i]
        ):
            rec["generation_template"][i] = -1
            rec["generation_seed"][i] = -1
    rec["attempt_idx"] = np.asarray(att_idx, np.int64)
    rec["attempt_r"] = np.vstack(att_r) if att_r else np.zeros((0, m), np.float32)
    return rec


def _deliver_chunk(ks: list[int]) -> dict:
    assert _WORKER is not None
    return _deliver_range(ks, _WORKER)


def deliver_fine(
    *,
    rooms: FineRooms,
    cell_of: np.ndarray,
    dirs: np.ndarray,
    targets: np.ndarray,
    elongation: np.ndarray,
    flatness: np.ndarray,
    sphericity: np.ndarray,
    particle_ids: np.ndarray,
    subdiv: int = 3,
    l_max: int = 24,
    alpha: float = 0.8,
    film_mm: float | None = None,
    volume_tol: float = 0.05,
    rotations: int = 16,
    seed: int = 2026,
    iters: int = 12,
    q: float = 0.2,
    enforce_starve: bool = False,
    starve_tol: float = 0.05,
    form_iters: int = 6,
    form_tol: float = 0.005,
    aspect_warn: float = 0.1,
    aspect_max: float = 3.0,
    vertex_replace_form_mode: str = "compose",
    vertex_replace_form_err: float = 0.15,
    vertex_replace: bool = True,
    vertex_replace_anchor_samples: int = 64,
    only: np.ndarray | None = None,
    workers: int = 1,
    recovery: bool = True,
    fallback: bool = FALLBACK_DEFAULT,
    fallback_cell_source: bool = FALLBACK_CELL_SOURCE,
    fallback_affine: bool = False,
    texture_amplitude: np.ndarray | None = None,
    mtd_over_r_target: np.ndarray | None = None,
    carve_base: str = "room",
    bilateral_l_min: int = 4,
    bilateral_l_max: int = 10,
    bilateral_vol_preserve: bool = True,
    bilateral_anisotropy_frac: float = 0.8,
    bilateral_positive_cap: float = 0.08,
    bilateral_native_mesh: bool = False,
    bilateral_native_min_vertices: int = 24,
    bilateral_native_min_diameter_mm: float = 0.6,
    bilateral_headroom: bool = True,
    bilateral_anchor_mode: str = "off",
    bilateral_anchor_reserve: float = 0.02,
    bilateral_anchor_gain_cap: float = 1.6,
    bilateral_arm_ratio: float = 0.0,
    measured_radii: np.ndarray | None = None,
    measured_scale: float = 1.0,
    shape_base_sigma_max: float = 0.0,
    generative_bank=None,
    generative_perturbation: float = 0.12,
    virtual_paste_cells: np.ndarray | None = None,
    log: Callable[[str], None] | None = None,
) -> FineDelivery:
    import time

    carve_base = canonical_carve_base(carve_base)

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    n_in = len(particle_ids)
    generation_ids = np.asarray(particle_ids, np.int64)
    _gated = [
        ("cell_of", cell_of),
        ("targets", targets),
        ("elongation", elongation),
        ("flatness", flatness),
        ("sphericity", sphericity),
    ]
    if texture_amplitude is not None:
        _gated.append(("texture_amplitude", texture_amplitude))
    if mtd_over_r_target is not None:
        _gated.append(("mtd_over_r_target", mtd_over_r_target))
    for _name, _arr in _gated:
        _n = len(np.asarray(_arr))
        if _n != n_in:
            raise ValueError(
                f"deliver_fine: {_name} length {_n} != particle_ids length {n_in}; subset delivery must pass the **full** inputs to only=, do not truncate"
            )
    if only is not None:
        keep = np.asarray(only, np.int64)
        generation_ids = generation_ids[keep]
        particle_ids = np.asarray(particle_ids, np.int64)[keep]
        cell_of = np.asarray(cell_of, np.int64)[keep]
        targets = np.asarray(targets, float)[keep]
        elongation = np.asarray(elongation, float)[keep]
        flatness = np.asarray(flatness, float)[keep]
        sphericity = np.asarray(sphericity, float)[keep]
        if texture_amplitude is not None:
            texture_amplitude = np.asarray(texture_amplitude, float)[keep]
        if mtd_over_r_target is not None:
            mtd_over_r_target = np.asarray(mtd_over_r_target, float)[keep]
    n = len(particle_ids)
    m = len(dirs)
    amp = None if texture_amplitude is None else np.asarray(texture_amplitude, float)
    tex = CarveTexture(int(subdiv), l_min=2, l_max=int(l_max), alpha=float(alpha))
    if generative_bank is not None:
        from laguerre_core.free_domain._generative_bank import GenerativeBank

        if not isinstance(generative_bank, GenerativeBank):
            generative_bank = GenerativeBank.load(generative_bank, tex, q=q)
        generative_bank.validate(tex, q)
        if not np.array_equal(dirs, tex.dirs):
            raise ValueError("Generative bank grid differs from delivery directions")
        if len(np.unique(generation_ids)) != len(generation_ids):
            raise ValueError("Generated particles require unique particle identities")
        if (
            mtd_over_r_target is None
            or amp is None
            or carve_base not in ("room", "shape", "synth", "synth+shape")
        ):
            raise ValueError(
                "Generative bank requires joint MTD targets and a synthetic candidate route"
            )
        if not 0.03 <= generative_perturbation <= 0.5:
            raise ValueError("Independent perturbation must be in [0.03, 0.5]")
    _log(
        f"  generative_bank={getattr(generative_bank, 'digest', None) or ('in-memory' if generative_bank else 'off')}; source=explicit argument; default off pending full-population validation"
    )
    bilateral_basis = None
    if str(carve_base) == "in_cell":
        from laguerre_core.free_domain._bilateral_texture import (
            BilateralBasis,
            BilateralTextureSpec,
        )

        bilateral_spec = BilateralTextureSpec(
            l_min=int(bilateral_l_min),
            l_max=int(bilateral_l_max),
            positive_cap=float(bilateral_positive_cap),
            preserve_volume=bool(bilateral_vol_preserve),
        )
        bilateral_spec.validate()
        bilateral_basis = BilateralBasis.build(dirs, sphere_faces(dirs), bilateral_spec)
        _log(
            f"  in_cell (RCS): ell band {int(bilateral_l_min)}…{int(bilateral_l_max)},  volume {bool(bilateral_vol_preserve)}, aniso {float(bilateral_anisotropy_frac):.2f}, positive cap {float(bilateral_positive_cap):.3f}; boundary "
            + (
                "native polyhedron"
                if bool(bilateral_native_mesh)
                else "642-direction mesh"
            )
            + (
                ""
                if str(bilateral_anchor_mode) != "wall"
                else f"; wall anchoring reserve {float(bilateral_anchor_reserve):.3f}, gain cap {float(bilateral_anchor_gain_cap):.2f}, arm {float(bilateral_arm_ratio):.2f}"
            )
        )
    bank = rotation_bank(int(rotations), int(seed) + 11)
    out = FineDelivery(
        raw_volume=np.full(n, np.nan),
        delivery_arm=np.full(n, "", dtype="<U20"),
        placement_shift_mm=np.full(n, np.nan),
        placement_scale=np.full(n, np.nan),
        fit_attempt=np.full(n, np.nan),
        form_err=np.full(n, np.nan),
        base_err=np.full(n, np.nan),
        shrink_k=np.full(n, np.nan),
        particle_ids=np.asarray(particle_ids, np.int64),
        centroids=np.zeros((n, 3)),
        rotations=np.tile(np.eye(3), (n, 1, 1)),
        radii=np.zeros((n, m), np.float32),
        target_volume=np.asarray(targets, float),
        volume=np.zeros(n),
        volume_error=np.zeros(n),
        fit=np.ones(n),
        thin_ratio=np.empty(n),
        refused=np.zeros(n, bool),
        refuse_reason=np.full(n, "", dtype="<U16"),
        residual=np.zeros(n),
        psi=np.zeros(n),
        elongation=np.zeros(n),
        flatness=np.zeros(n),
        target_psi=np.asarray(sphericity, float),
        target_elongation=np.asarray(elongation, float),
        target_flatness=np.asarray(flatness, float),
        volume_tol=float(volume_tol),
        refused_attempt=np.zeros((0, m), np.float32),
        recovered=np.zeros(n, bool),
        fallback=np.zeros(n, bool),
        fallback_reason=np.full(n, "", dtype="<U16"),
        vertex_replaced=np.zeros(n, bool),
        vertex_replace_lambda=np.full(n, np.nan),
        vertex_replace_source=np.full(n, "", dtype="<U16"),
        vertex_replace_form_err=np.full(n, np.nan),
        wall_contact_area_frac=np.full(n, np.nan),
        envelope_vertex_contact_frac=np.full(n, np.nan),
        texture_alpha=np.full(n, np.nan),
        generation_template=np.full(n, -1, np.int64),
        generation_seed=np.full(n, -1, np.int64),
        native_eligibility_rejected=np.zeros(n, bool),
        native_eligibility_reason=np.full(n, "", dtype="<U16"),
    )
    attempt: list[tuple[int, np.ndarray]] = []
    t0 = time.time()
    w = {
        "rooms": rooms,
        "tex": tex,
        "dirs": dirs,
        "bank": bank,
        "seed": int(seed),
        "cell_of": np.asarray(cell_of, np.int64),
        "targets": np.asarray(targets, float),
        "elongation": np.asarray(elongation, float),
        "flatness": np.asarray(flatness, float),
        "sphericity": np.asarray(sphericity, float),
        "film_mm": film_mm,
        "volume_tol": float(volume_tol),
        "aspect_warn": float(aspect_warn),
        "aspect_max": float(aspect_max),
        "vertex_replace": bool(vertex_replace),
        "vertex_replace_anchor_samples": int(vertex_replace_anchor_samples),
        "vertex_replace_form_mode": str(vertex_replace_form_mode),
        "vertex_replace_form_err": float(vertex_replace_form_err),
        "iters": int(iters),
        "q": float(q),
        "form_iters": int(form_iters),
        "form_tol": float(form_tol),
        "recovery": bool(recovery),
        "fallback": bool(fallback),
        "fallback_cell_source": bool(fallback_cell_source),
        "texture_amplitude": amp,
        "mtd_over_r_target": None
        if mtd_over_r_target is None
        else np.asarray(mtd_over_r_target, float),
        "carve_base": str(carve_base),
        "bilateral_anisotropy_frac": float(bilateral_anisotropy_frac),
        "bilateral_positive_cap": float(bilateral_positive_cap),
        "bilateral_native_mesh": bool(bilateral_native_mesh),
        "bilateral_native_min_vertices": int(bilateral_native_min_vertices),
        "bilateral_native_min_diameter_mm": float(bilateral_native_min_diameter_mm),
        "bilateral_headroom": bool(bilateral_headroom),
        "bilateral_anchor_mode": str(bilateral_anchor_mode),
        "bilateral_anchor_reserve": float(bilateral_anchor_reserve),
        "bilateral_anchor_gain_cap": float(bilateral_anchor_gain_cap),
        "bilateral_arm_ratio": float(bilateral_arm_ratio),
        "bilateral_basis": bilateral_basis,
        "measured_radii": None
        if measured_radii is None
        else np.asarray(measured_radii, np.float32),
        "measured_scale": float(measured_scale),
        "shape_base_sigma_max": float(shape_base_sigma_max),
        "generative_bank": generative_bank,
        "generative_perturbation": float(generative_perturbation),
        "generation_ids": generation_ids,
        "sphere_faces": None if rooms.obs_groups is None else sphere_faces(dirs),
        "enforce_starve": bool(enforce_starve),
        "starve_tol": float(starve_tol),
    }
    if int(workers) <= 0:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    workers = max(1, int(workers))
    enforce_cells_not_starved(
        rooms,
        np.asarray(cell_of, np.int64)[:n],
        dirs,
        np.asarray(targets, float)[:n],
        tol=float(w.get("starve_tol", 0.05)),
        workers=workers,
        log=_log,
        raise_on_fail=bool(w.get("enforce_starve", False)),
    )
    if workers > 1 and n > 4 * workers:
        global _WORKER
        ks_parts = [
            list(range(start, min(start + 256, n))) for start in range(0, n, 256)
        ]
        _log(
            f"  fine: {workers} workers x {len(ks_parts)} chunks (bitwise equal to serial)"
        )
        _WORKER = w
        try:
            with mp.get_context("fork").Pool(workers) as pool:
                parts = pool.map(_deliver_chunk, ks_parts, chunksize=1)
        finally:
            _WORKER = None
    else:
        ks_parts = [list(range(n))]
        parts = [_deliver_range(ks_parts[0], w)]
    _arm2_native_meshes: dict[int, tuple] = {}
    for ks, rec in zip(ks_parts, parts, strict=True):
        idx = np.asarray(ks, np.int64)
        for name in (
            "thin_ratio",
            "fit",
            "rotations",
            "centroids",
            "residual",
            "psi",
            "volume",
            "volume_error",
            "refused",
            "refuse_reason",
            "radii",
            "elongation",
            "flatness",
            "recovered",
            "fallback",
            "fallback_reason",
            "vertex_replaced",
            "vertex_replace_lambda",
            "vertex_replace_source",
            "vertex_replace_form_err",
            "native_eligibility_rejected",
            "native_eligibility_reason",
            "texture_alpha",
            "generation_template",
            "generation_seed",
            "raw_volume",
            "fit_attempt",
            "form_err",
            "base_err",
            "shrink_k",
            "delivery_arm",
            "placement_shift_mm",
            "placement_scale",
        ):
            getattr(out, name)[idx] = rec[name]
        _native_here = {int(idx[i]) for i in rec["native_meshes"]}
        for _lipos, k in enumerate(idx):
            out_k = int(k)
            cell_k = int(cell_of[out_k])
            _hv, _hf, _vn, _vd = rooms.hull(cell_k)
            _r_eq = (3.0 * float(out.volume[out_k]) / (4.0 * np.pi)) ** (1.0 / 3.0)
            if out_k in _native_here:
                _nv, _nf = rec["native_meshes"][int(_lipos)]
                _o = np.asarray(_nv, float).mean(axis=0)
                _rel = np.asarray(_nv, float) - _o
                _rr = np.linalg.norm(_rel, axis=1)
                out.wall_contact_area_frac[out_k] = facet_parallel_area_fraction(
                    _rr,
                    _rel / np.maximum(_rr, 1e-30)[:, None],
                    _nf,
                    _vn,
                    _vd,
                    _o,
                    _r_eq,
                )
                out.envelope_vertex_contact_frac[out_k] = np.nan
                continue
            out.wall_contact_area_frac[out_k] = facet_parallel_area_fraction(
                out.radii[out_k], dirs, tex.faces, _vn, _vd, out.centroids[out_k], _r_eq
            )
            out.envelope_vertex_contact_frac[out_k] = envelope_vertex_contact_fraction(
                out.radii[out_k], rooms.radial(cell_k, dirs, out.centroids[out_k])
            )
        for _li, _m in rec["native_meshes"].items():
            _arm2_native_meshes[int(idx[int(_li)])] = _m
        if len(rec["attempt_idx"]):
            attempt.extend(
                (
                    (int(idx[i]), rec["attempt_r"][j])
                    for j, i in enumerate(rec["attempt_idx"])
                )
            )
    if attempt:
        attempt.sort(key=lambda t: t[0])
        out.refused_attempt = np.vstack([a for _, a in attempt])
    out.native_meshes = dict(_arm2_native_meshes)
    out.native_allocations = {}
    out.fallback_form_refinement = {}
    out.fallback_amplitude = np.full(n, np.nan)
    out.fallback_source = np.full(n, "", dtype="<U24")
    if fallback:
        from laguerre_core.free_domain._native_fallback import (
            construct_connected_transfer,
            construct_in_paste_cell,
            construct_native,
            improve_anisotropic_mesh,
            mesh_measure,
            normalize_certified_mesh,
        )
        from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

        donors = (
            set()
            if virtual_paste_cells is None
            else set(np.asarray(virtual_paste_cells, np.int64).tolist())
        )
        if donors.intersection(np.asarray(cell_of, np.int64).tolist()):
            raise ValueError(
                "Virtual-paste donors must not include prescribed aggregate cells"
            )
        for k in np.flatnonzero(out.refused | out.fallback):
            cell = int(cell_of[k])
            reason = str(
                out.refuse_reason[k] if out.refused[k] else out.fallback_reason[k]
            )
            got = None
            if not out.refused[k]:
                world = (
                    out.radii[k, :, None].astype(float) * dirs @ out.rotations[k].T
                    + out.centroids[k]
                )
                got = normalize_certified_mesh(
                    rooms,
                    cell,
                    float(out.target_volume[k]),
                    world,
                    tex.faces,
                    out.centroids[k],
                )
            if got is None:
                try:
                    got = construct_native(rooms, cell, float(out.target_volume[k]))
                except RuntimeError as exc:
                    if not donors:
                        raise RuntimeError(
                            f"Prescribed aggregate {int(out.particle_ids[k])}: {exc}"
                        ) from exc
                    try:
                        got = construct_connected_transfer(
                            rooms, cell, float(out.target_volume[k]), sorted(donors)
                        )
                    except RuntimeError:
                        got = construct_in_paste_cell(
                            rooms, cell, float(out.target_volume[k]), sorted(donors)
                        )
                    donors.remove(got[2]["donor_cell"])
                    out.native_allocations[int(k)] = {
                        "particle_id": int(out.particle_ids[k]),
                        "original_cell": cell,
                        **got[2],
                    }
            _cell_tex = (
                int(got[2]["donor_cell"])
                if isinstance(got[2], dict)
                and got[2].get("source") == "paste_cell_relocation"
                else int(cell)
            )
            if fallback_affine:
                got = improve_anisotropic_mesh(
                    rooms,
                    _cell_tex,
                    got,
                    float(out.target_elongation[k]),
                    float(out.target_flatness[k]),
                    float(out.target_psi[k]),
                )
            vertices, faces, info = got
            from laguerre_core.free_domain._fallback_texture import (
                max_halfspace_violation,
                star_volume,
                texture_native_mesh,
            )

            try:
                _cands: list[np.ndarray] = []
                try:
                    _cands.extend(
                        legal_free_anchors(
                            rooms,
                            int(_cell_tex),
                            extra=(np.asarray(vertices, float).mean(axis=0),),
                        )
                    )
                except Exception:
                    pass
                _cands.append(np.asarray(vertices, float).mean(axis=0))
                _cands.append(np.asarray(rooms.centroid[int(_cell_tex)], float))
                if rooms.seed is not None:
                    _cands.append(np.asarray(rooms.seed[int(_cell_tex)], float))
                _wall, _c0 = (None, None)
                _hv_check, _hf_check, _hs_n, _hs_d = rooms.hull(int(_cell_tex))
                _cell_vol = float(rooms.volume[int(_cell_tex)])
                for _ca in _cands:
                    _w = np.asarray(rooms.radial(int(_cell_tex), dirs, _ca), float)
                    if not (
                        np.all(np.isfinite(_w)) and float(_w.max(initial=0.0)) > 0.0
                    ):
                        continue
                    if (
                        float(star_volume(dirs, sphere_faces(dirs), _w))
                        > 2.0 * _cell_vol
                    ):
                        continue
                    _wall, _c0 = (_w, _ca)
                    break
                if _wall is None:
                    from laguerre_core.free_domain._surface_spectrum import (
                        radial_from_mesh as _radial_from_mesh,
                    )

                    _vv = np.asarray(vertices, float)
                    _r_self = _radial_from_mesh(
                        dirs,
                        _vv - _vv.mean(axis=0),
                        np.asarray(faces, np.int64),
                        origin=np.zeros(3),
                    )
                    _r_self = np.where(
                        np.isfinite(_r_self) & (_r_self > 0.0), _r_self, 1e-09
                    )
                    _wall = 1.03 * _r_self
                    _c0 = None
                if _wall is not None:
                    _tv, _tf, _tinfo = texture_native_mesh(
                        np.asarray(vertices, float),
                        np.asarray(faces, np.int64),
                        wall=_wall,
                        dirs=dirs,
                        sphere_faces=tex.faces,
                        target_volume=float(out.target_volume[k]),
                        seed=int(seed) + int(k),
                    )
            except Exception as _exc:
                _tinfo = {
                    "applied": False,
                    "reason": f"error:{type(_exc).__name__}",
                    "amplitude": 0.0,
                }
                _tv = np.asarray(vertices, float)
                _tf = np.asarray(faces, np.int64)
            if _tinfo.get("applied"):
                _viol = max_halfspace_violation(np.asarray(_tv, float), _hs_n, _hs_d)
                _tol = 1e-06 * max(float(np.max(np.abs(_hs_d))), 1e-09)
                if _viol <= _tol:
                    vertices, faces = (
                        np.asarray(_tv, float),
                        np.asarray(_tf, np.int64),
                    )
                else:
                    _tinfo = {
                        **_tinfo,
                        "applied": False,
                        "reason": "containment_violation",
                        "max_violation_mm": float(_viol),
                    }
            info = {**info, "texture": _tinfo}
            out.fallback_form_refinement[int(k)] = {
                "particle_id": int(out.particle_ids[k]),
                **info,
            }
            if int(k) in out.native_allocations:
                out.native_allocations[int(k)].update(info)
            out.native_meshes[int(k)] = (vertices, faces)
            out.refused[k] = False
            out.refuse_reason[k] = ""
            out.fallback[k] = True
            out.fallback_reason[k] = reason
            out.fallback_amplitude[k] = float(
                (info.get("texture") or {}).get("amplitude", 0.0)
            )
            out.fallback_source[k] = info["source"]
            out.centroids[k] = vertices.mean(axis=0)
            out.rotations[k] = np.eye(3)
            out.radii[k] = 0.0
            out.generation_template[k] = -1
            out.generation_seed[k] = -1
            volume, area = mesh_measure(vertices, faces)
            out.volume[k] = volume
            out.volume_error[k] = volume / out.target_volume[k] - 1.0
            out.residual[k] = info["residual_mm"]
            out.fit[k] = 1.0
            out.psi[k] = (36 * np.pi * volume * volume) ** (1 / 3) / area
            out.elongation[k], out.flatness[k] = compute_target_form_ratios(
                vertices, faces
            )
        if out.refused.any():
            raise RuntimeError(
                f"Prescribed aggregate construction failed: {out.particle_ids[out.refused].tolist()}"
            )
        out.refused_attempt = np.zeros((0, m), np.float32)
    out.n_recovered = int(out.recovered.sum())
    dt = time.time() - t0
    _log(
        f"fine delivery: {n} particles in {dt:.0f}s ({dt / max(n, 1) * 1000.0:.2f} ms/particle, volume recovery {out.n_recovered} particles; fallback (vol/conn kept) {int(np.asarray(out.fallback, bool).sum())} bodies; {len(bank) + 1} orientation/LP): delivered {int(out.delivered.sum())}, refused {int(out.refused.sum())} (target {out.target_volume[out.refused].sum():.3f} mm³)"
    )
    return out


_SCREEN_CTX: dict | None = None


def _screen_chunk(idx: list[int]) -> np.ndarray:
    ctx = _SCREEN_CTX
    rooms, cells, d, f, origins = (
        ctx["rooms"],
        ctx["cells"],
        ctx["d"],
        ctx["f"],
        ctx["origins"],
    )
    out = np.zeros(len(idx))
    for j, k in enumerate(idx):
        o = None if origins is None else np.asarray(origins[k], float)
        r = rooms.radial(int(cells[k]), d, o)
        out[j] = (
            0.0
            if not np.isfinite(r).all()
            else float(star_volumes(r[None, :], d, f)[0])
        )
    return out


def screen_star_volumes(
    rooms: FineRooms,
    cells: np.ndarray,
    dirs: np.ndarray,
    faces: np.ndarray,
    *,
    batch: int = 256,
    origins: np.ndarray | None = None,
    workers: int = 1,
) -> np.ndarray:
    cells = np.asarray(cells, np.int64)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    n = len(cells)
    if int(workers) <= 0:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    if int(workers) > 1 and n > 4 * int(workers):
        global _SCREEN_CTX
        parts = [c.tolist() for c in np.array_split(np.arange(n), int(workers) * 4)]
        _SCREEN_CTX = {
            "rooms": rooms,
            "cells": cells,
            "d": d,
            "f": f,
            "origins": origins,
        }
        try:
            with mp.get_context("fork").Pool(int(workers)) as pool:
                vals = pool.map(_screen_chunk, parts, chunksize=1)
        finally:
            _SCREEN_CTX = None
        return np.concatenate(vals)
    out = np.zeros(n)
    for s0 in range(0, n, max(int(batch), 1)):
        sl = slice(s0, min(s0 + int(batch), n))
        for j, cell in enumerate(cells[sl]):
            o = None if origins is None else np.asarray(origins[s0 + j], float)
            r = rooms.radial(int(cell), d, o)
            out[s0 + j] = (
                0.0
                if not np.isfinite(r).all()
                else float(star_volumes(r[None, :], d, f)[0])
            )
    return out


def _star_centroid_candidate(
    rooms: FineRooms,
    cell: int,
    d: np.ndarray,
    start: np.ndarray,
    *,
    iters: int = 2,
    damping: float = 0.5,
) -> np.ndarray:
    o = np.asarray(start, float).copy()
    for _ in range(max(int(iters), 0)):
        r = rooms.radial(int(cell), d, origin=o)
        ok = np.isfinite(r)
        if not ok.any():
            break
        p = o[None, :] + r[ok, None] * d[ok]
        w = np.maximum(r[ok], 0.0) ** 2
        s = float(w.sum())
        if s <= 0.0:
            break
        o = o + float(damping) * ((p * w[:, None]).sum(axis=0) / s - o)
    return o


def _escape_chebyshev_candidate(
    rooms: FineRooms, cell: int, cent: np.ndarray
) -> np.ndarray | None:
    groups = rooms.obs_groups[cell] if rooms.obs_groups is not None else None
    if not groups:
        return None
    esc_n, esc_d = ([], [])
    for nj, dj, _wv in groups:
        fviol = cent @ nj.T - dj
        if float(fviol.max()) < 0.0:
            k = int(np.argmax(fviol))
            esc_n.append(np.atleast_1d(-nj[k]))
            esc_d.append(np.atleast_1d(-dj[k]))
    if not esc_n:
        return None
    v = rooms.verts[rooms.vptr[cell] : rooms.vptr[cell + 1]]
    _inside, x0, margin = clip_cell_by_halfspaces(
        v, np.vstack(esc_n), np.concatenate(esc_d)
    )
    return None if margin <= 1e-09 else np.asarray(x0, float)


def _wall_escape_candidates(
    rooms: FineRooms,
    cell: int,
    anchor: np.ndarray,
    *,
    n_walls: int = 2,
    far_side: bool = True,
) -> list[np.ndarray]:
    groups = rooms.obs_groups[cell] if rooms.obs_groups is not None else None
    if not groups:
        return []
    v = np.asarray(rooms.verts[rooms.vptr[cell] : rooms.vptr[cell + 1]], float)
    a = np.asarray(anchor, float)
    order = sorted(
        range(len(groups)),
        key=lambda gi: -float((groups[gi][0] @ a - groups[gi][1]).max()),
    )
    out: list[np.ndarray] = []
    for gi in order[: max(int(n_walls), 0)]:
        nj, dj, wv = groups[gi]
        u = np.asarray(wv, float).mean(axis=0) - a
        nu = float(np.linalg.norm(u))
        if nu < 1e-09:
            continue
        ndu = nj @ (u / nu)
        ks = [int(np.argmax(ndu))] + ([int(np.argmin(ndu))] if far_side else [])
        for k in dict.fromkeys(ks):
            _i, x0, m = clip_cell_by_halfspaces(
                v, np.atleast_1d(-nj[k]), np.atleast_1d(-dj[k])
            )
            if m > 1e-09:
                out.append(np.asarray(x0, float))
    return out


def _corner_candidates(rooms: FineRooms, cell: int) -> list[np.ndarray]:
    v = np.asarray(rooms.verts[rooms.vptr[cell] : rooms.vptr[cell + 1]], float)
    lo, hi = (v.min(axis=0), v.max(axis=0))
    return [
        np.array([x, y, z], float)
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ]


def _best_anchor_for_cell(
    rooms: FineRooms,
    obstacles,
    cell: int,
    cur: np.ndarray,
    v_floor: float,
    *,
    d: np.ndarray,
    f: np.ndarray,
    tree,
    reach: np.ndarray,
    uniq: list,
    use_greedy: bool,
    use_star_centroid: bool,
    use_wall_escape: bool,
    use_corners: bool,
    use_site: bool,
    iters: int,
    damping: float,
    n_walls: int,
    dedupe: bool = True,
) -> tuple[tuple, int]:
    cell = int(cell)
    v_here = np.asarray(rooms.verts[rooms.vptr[cell] : rooms.vptr[cell + 1]], float)
    _dedupe = bool(dedupe)
    _seen_raw: dict[bytes, bool] = {}
    _seen_scene: set = set()
    best: tuple | None = None
    n_illegal = 0

    def _bt(p) -> bytes:
        return np.asarray(p, float).tobytes()

    def _dg(x) -> int:
        return 0 if x is None else hash(np.ascontiguousarray(x, dtype=float).tobytes())

    raw: list[tuple[str, np.ndarray]] = [] if _dedupe else [("current", cur)]
    if _dedupe:
        _nrm, _off = rooms.hull(cell)[2:4]
        _cur_bad = (
            bool(rooms.obs_bad_anchor[cell])
            if rooms.obs_bad_anchor is not None
            else False
        )
        _cur_fin = bool(np.isfinite(np.asarray(cur, float)).all())
        _cur_ok = (
            _cur_fin
            and (not _cur_bad)
            and (float((_nrm @ np.asarray(cur, float) - _off).max()) <= -1e-09)
        )
        if _cur_fin:
            _seen_raw[_bt(cur)] = not _cur_ok
            if _cur_ok:
                _cur_groups = (
                    list(rooms.obs_groups[cell]) if rooms.obs_groups[cell] else None
                )
                best = (
                    float(v_floor),
                    cur,
                    rooms.obs_n[cell],
                    rooms.obs_d[cell],
                    _cur_groups,
                    False,
                    "current",
                )
                _seen_scene.add(
                    (_bt(cur), _dg(rooms.obs_n[cell]), _dg(rooms.obs_d[cell]))
                )
            else:
                n_illegal += 1
    if use_greedy:
        a_g, _v_g, _v0 = refine_room_anchor(rooms, cell, d, f, iters=max(int(iters), 1))
        raw.append(("greedy", a_g))
    if use_star_centroid:
        raw.append(
            (
                "star_centroid",
                _star_centroid_candidate(
                    rooms, cell, d, cur, iters=int(iters), damping=float(damping)
                ),
            )
        )
    if use_wall_escape:
        for a_w in _wall_escape_candidates(rooms, cell, cur, n_walls=int(n_walls)):
            raw.append(("wall_escape", a_w))
    if use_corners:
        for a_c in _corner_candidates(rooms, cell):
            raw.append(("corner", a_c))
    if use_site and rooms.seed is not None:
        raw.append(("site", np.asarray(rooms.seed[cell], float)))
    for name, p0 in raw:
        p0 = np.asarray(p0, float)
        if not np.isfinite(p0).all():
            continue
        _rb = _bt(p0)
        if _dedupe:
            _prev = _seen_raw.get(_rb)
            if _prev is not None:
                if _prev:
                    n_illegal += 1
                continue
        anchor, groups, ns, ds, _v, is_bad = omega_scene_for_cell(
            v_here, p0, obstacles, tree=tree, reach=reach, uniq=uniq
        )
        a_use = cur if anchor is None else np.asarray(anchor, float)
        _, _, _nrm, _off = rooms.hull(cell)
        if is_bad or float((_nrm @ a_use - _off).max()) > -1e-09:
            n_illegal += 1
            if _dedupe:
                _seen_raw[_rb] = True
            continue
        if _dedupe:
            _scene_key = (_bt(a_use), _dg(ns), _dg(ds))
            if _scene_key in _seen_scene:
                _seen_raw[_rb] = False
                continue
            _seen_scene.add(_scene_key)
            _seen_raw[_rb] = False
        keep_n, keep_d, keep_g, keep_b = (
            rooms.obs_n[cell],
            rooms.obs_d[cell],
            rooms.obs_groups[cell],
            rooms.obs_bad_anchor[cell],
        )
        rooms.obs_n[cell], rooms.obs_d[cell] = (ns, ds)
        rooms.obs_groups[cell] = list(groups) if groups else None
        rooms.obs_bad_anchor[cell] = bool(is_bad)
        r = rooms.radial(cell, d, origin=a_use)
        star = (
            0.0
            if not np.isfinite(r).all()
            else float(star_volumes(r[None, :], d, f)[0])
        )
        rooms.obs_n[cell], rooms.obs_d[cell] = (keep_n, keep_d)
        rooms.obs_groups[cell], rooms.obs_bad_anchor[cell] = (keep_g, keep_b)
        if best is None or star > best[0] * (1.0 + 1e-12):
            best = (
                star,
                a_use,
                ns,
                ds,
                list(groups) if groups else None,
                bool(is_bad),
                name,
            )
    if best is None:
        best = (
            float(v_floor),
            cur,
            None,
            None,
            list(rooms.obs_groups[cell]) if rooms.obs_groups[cell] else None,
            bool(rooms.obs_bad_anchor[cell]),
            "current",
        )
    return (best, n_illegal)


_SEARCH_CTX: dict | None = None


def _search_chunk(idx: list[int]) -> list[tuple]:
    ctx = _SEARCH_CTX
    rooms, obstacles = (ctx["rooms"], ctx["obstacles"])
    cells_lim, v_lim, seed = (ctx["cells_lim"], ctx["v_lim"], ctx["seed"])
    opts = ctx["opts"]
    uniq: list = [None] * int(obstacles.n)
    out: list[tuple] = []
    for j in idx:
        cell = int(cells_lim[j])
        best, n_ill = _best_anchor_for_cell(
            rooms,
            obstacles,
            cell,
            seed[cell],
            float(v_lim[j]),
            d=ctx["d"],
            f=ctx["f"],
            tree=ctx["tree"],
            reach=ctx["reach"],
            uniq=uniq,
            **opts,
        )
        out.append((int(j), best, n_ill))
    return out


def repair_room_anchors(
    rooms: FineRooms,
    obstacles,
    cells: np.ndarray,
    targets: np.ndarray,
    *,
    dirs: np.ndarray,
    faces: np.ndarray,
    iters: int = 2,
    damping: float = 0.5,
    batch: int = 256,
    use_greedy: bool = True,
    use_star_centroid: bool = True,
    use_corners: bool = True,
    use_wall_escape: bool = True,
    n_walls: int = 2,
    use_site: bool = False,
    workers: int = 1,
    search_workers: int = 1,
    reattach_full: bool = True,
    search_dedupe: bool = True,
    log: Callable[[str], None] | None = None,
) -> dict:

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    cells = np.asarray(cells, np.int64)
    tgt = np.asarray(targets, float)
    d = np.asarray(dirs, float)
    f = np.asarray(faces, np.int64)
    t0 = time.time()
    v_before = screen_star_volumes(
        rooms, cells, d, f, batch=int(batch), workers=int(workers)
    )
    lim = np.flatnonzero(v_before < tgt * (1.0 - 1e-12))
    _log(
        f"  anchor repair: {len(lim)}/{len(cells)} cells limited, material {tgt[lim].sum():.3f} mm³; deficit {float(np.maximum(tgt[lim] - v_before[lim], 0).sum()):.3f} mm³; screened in {time.time() - t0:.0f}s"
    )
    rep: dict = {
        "n_screen": int(len(cells)),
        "n_limited": int(len(lim)),
        "n_limited_after": int(len(lim)),
        "n_meeting_before": int((v_before >= tgt).sum()),
        "deficit_before_mm3": float(np.maximum(tgt - v_before, 0).sum()),
        "n_improved": 0,
        "n_moved_anchor": 0,
        "n_worse_reverted": 0,
        "n_illegal_rejected": 0,
        "choice_hist": {},
        "seconds": float(time.time() - t0),
    }
    if not len(lim):
        rep["n_meeting_after"] = rep["n_meeting_before"]
        rep["deficit_after_mm3"] = rep["deficit_before_mm3"]
        return rep
    keep = {k: list(getattr(rooms, k)) for k in ("obs_n", "obs_d", "obs_groups")}
    keep["centroid"] = np.asarray(rooms.centroid, float).copy()
    keep["bad"] = np.asarray(rooms.obs_bad_anchor, bool).copy()
    seed = np.asarray(rooms.centroid, float).copy()
    chosen = np.zeros((len(lim), 3))
    from scipy.spatial import cKDTree

    _tree = cKDTree(np.asarray(obstacles.center, float))
    _reach = np.asarray(obstacles.reach_radius, float)
    _uniq: list = [None] * int(obstacles.n)
    _src = [
        s
        for s, on in (
            ("current", True),
            ("greedy", bool(use_greedy)),
            ("star_centroid", bool(use_star_centroid)),
            ("wall_escape", bool(use_wall_escape)),
            ("corner", bool(use_corners)),
            ("site", bool(use_site) and rooms.seed is not None),
        )
        if on
    ]
    _t_search = time.time()
    _log(
        f"  anchor repair: {len(lim)} cells, sources {'/'.join(_src)}, star field per candidate"
        + (
            "; **candidate dedupe on** (same point / same scene / current anchor)"
            if search_dedupe
            else ""
        )
    )
    _opts = {
        "use_greedy": bool(use_greedy),
        "use_star_centroid": bool(use_star_centroid),
        "use_wall_escape": bool(use_wall_escape),
        "use_corners": bool(use_corners),
        "use_site": bool(use_site),
        "iters": int(iters),
        "damping": float(damping),
        "n_walls": int(n_walls),
        "dedupe": bool(search_dedupe),
    }
    chosen_scene = [None] * len(lim)
    names = [None] * len(lim)
    _n_lim = len(lim)
    _sw = int(search_workers)
    if _sw <= 0:
        _sw = max(1, min(8, (os.cpu_count() or 2) - 1))
    if _sw > 1 and _n_lim > 4 * _sw:
        global _SEARCH_CTX
        parts = [c.tolist() for c in np.array_split(np.arange(_n_lim), _sw * 4)]
        _SEARCH_CTX = {
            "rooms": rooms,
            "obstacles": obstacles,
            "cells_lim": cells[lim],
            "v_lim": v_before[lim],
            "seed": seed,
            "d": d,
            "f": f,
            "tree": _tree,
            "reach": _reach,
            "opts": _opts,
        }
        try:
            with mp.get_context("fork").Pool(_sw) as pool:
                chunks = pool.map(_search_chunk, parts, chunksize=1)
        finally:
            _SEARCH_CTX = None
        results = [r for chunk in chunks for r in chunk]
    else:
        results = []
        for j in range(_n_lim):
            best, n_ill = _best_anchor_for_cell(
                rooms,
                obstacles,
                int(cells[lim][j]),
                seed[int(cells[lim][j])],
                float(v_before[lim[j]]),
                d=d,
                f=f,
                tree=_tree,
                reach=_reach,
                uniq=_uniq,
                **_opts,
            )
            results.append((j, best, n_ill))
    for j, best, n_ill in results:
        rep["n_illegal_rejected"] += int(n_ill)
        chosen[j] = best[1]
        chosen_scene[j] = best
        names[j] = best[6]
    from collections import Counter

    rep["choice_hist"] = dict(Counter(names))
    rep["n_moved_anchor"] = int(
        np.sum(np.linalg.norm(chosen - seed[cells[lim]], axis=1) > 1e-09)
    )
    _log(
        f"  anchor repair: search done for {len(lim)} cells, {time.time() - _t_search:.0f}s(moved {rep['n_moved_anchor']} anchors; illegal and rejected {rep['n_illegal_rejected']}; chosen {rep['choice_hist']})"
    )
    seed[cells[lim]] = chosen
    rooms.centroid = seed
    for j, cell in enumerate(cells[lim]):
        cell = int(cell)
        _star, _a, ns, ds, groups, is_bad, _name = chosen_scene[j]
        rooms.obs_n[cell], rooms.obs_d[cell] = (ns, ds)
        rooms.obs_groups[cell] = groups
        rooms.obs_bad_anchor[cell] = bool(is_bad)
    _t_attach = time.time()
    if reattach_full:
        attach_omega_constraints(rooms, obstacles, log=None)
        _attach_note = f"all {rooms.n_cell} cells"
    else:
        attach_omega_constraints(rooms, obstacles, log=None, cells=cells[lim])
        _attach_note = f"only the moved {len(lim)} / {rooms.n_cell}"
    _log(
        f"  anchor repair: Ω′ re-attached ({_attach_note}) {time.time() - _t_attach:.0f}s"
    )
    t1 = time.time()
    v_after = v_before.copy()
    v_after[lim] = screen_star_volumes(
        rooms, cells[lim], d, f, batch=int(batch), workers=int(workers)
    )
    _log(
        f"  anchor repair: moved {rep['n_moved_anchor']} anchors, re-attached Ω′ and re-evaluated (only the moved {len(lim)} / {len(cells)} cells, saving {100.0 * (1.0 - len(lim) / max(len(cells), 1)):.1f} %) {time.time() - t1:.0f}s(illegal candidates rejected {rep['n_illegal_rejected']} times)"
    )
    worse = np.flatnonzero(v_after < v_before - 1e-12)
    if len(worse):
        bad_new = np.asarray(rooms.obs_bad_anchor, bool)
        cells_w = cells[worse]
        prev_bad = keep["bad"][cells_w] & ~bad_new[cells_w]
        for cell in cells_w:
            rooms.obs_n[cell] = keep["obs_n"][cell]
            rooms.obs_d[cell] = keep["obs_d"][cell]
            rooms.obs_groups[cell] = keep["obs_groups"][cell]
            rooms.centroid[cell] = keep["centroid"][cell]
            rooms.obs_bad_anchor[cell] = keep["bad"][cell]
        v_after[worse] = v_before[worse]
        rep["n_worse_reverted"] = int(len(worse))
        _log(
            f"  anchor repair: {len(worse)} cells worsened after refinement; {int(prev_bad.sum())} of them became empty rooms ⇒ per-cell revert to the original anchor"
        )
    rep["n_improved"] = int(np.sum(v_after[lim] > v_before[lim] + 1e-12))
    rep["n_meeting_after"] = int((v_after >= tgt).sum())
    rep["n_limited_after"] = int((v_after < tgt * (1.0 - 1e-12)).sum())
    rep["deficit_after_mm3"] = float(np.maximum(tgt - v_after, 0).sum())
    rep["seconds"] = float(time.time() - t0)
    rep["meeting_gain"] = int(rep["n_meeting_after"] - rep["n_meeting_before"])
    rep["note"] = (
        "moves only the anchor and the Ω′ constraints recomputed from it, never the weights ⇒ partition / cells / solver target books unchanged; the per-particle ratchet is on **star volume** (a shape ratchet is not implemented)"
    )
    return rep
