from __future__ import annotations
import os
import time
from dataclasses import dataclass
import numpy as np
from laguerre_core.free_domain._backend import load_kernel
from laguerre_core.free_domain._obstacles import ObstacleSet

__all__ = [
    "FreeCells",
    "ClipResult",
    "body_volume_in_domain",
    "box_domain_limits",
    "free_cells",
    "clip_cells",
    "free_domain_target_scale",
    "omega_cut_enabled",
    "thin_ratio_from_verts",
]


def thin_ratio_from_verts(
    vert_ptr: np.ndarray, verts: np.ndarray, n: int | None = None
) -> np.ndarray:
    ptr = np.asarray(vert_ptr, np.int64)
    v = np.asarray(verts, float)
    n_cell = len(ptr) - 1 if n is None else int(n)
    out = np.ones(n_cell, dtype=float)
    if n_cell <= 0 or v.size == 0:
        return out
    cnt = np.diff(ptr)
    if cnt.sum() == 0:
        return out
    idx = np.repeat(np.arange(n_cell), cnt)
    from scipy.sparse import csr_matrix

    m = csr_matrix((np.ones(len(v)), (idx, np.arange(len(v)))), shape=(n_cell, len(v)))
    counts = np.asarray(m.sum(axis=1)).ravel()
    mean = np.asarray(m @ v) / np.maximum(counts, 1.0)[:, None]
    d = v - mean[idx]
    q = (d[:, :, None] * d[:, None, :]).reshape(len(v), 9)
    cov = (
        np.asarray(m @ q).reshape(n_cell, 3, 3) / np.maximum(counts, 1.0)[:, None, None]
    )
    _evals, evecs = np.linalg.eigh(cov)
    proj = np.einsum("vj,vji->vi", d, evecs[idx])
    ok = cnt >= 4
    if not ok.any():
        return out
    start = np.minimum(ptr[:-1], max(len(proj) - 1, 0))
    ext = np.maximum.reduceat(proj, start, axis=0) - np.minimum.reduceat(
        proj, start, axis=0
    )
    out[ok] = ext[ok].min(axis=1) / np.maximum(ext[ok].max(axis=1), 1e-30)
    return out


@dataclass
class FreeCells:
    n: int
    cell_ids: np.ndarray
    volume: np.ndarray
    centroid: np.ndarray
    radius: np.ndarray
    cell_ptr: np.ndarray
    face_normal: np.ndarray
    face_rhs: np.ndarray
    face_area: np.ndarray
    face_adjacent: np.ndarray
    face_vert_ptr: np.ndarray
    face_verts: np.ndarray
    cell_vert_ptr: np.ndarray
    cell_verts: np.ndarray
    wall_s: float = 0.0

    @staticmethod
    def _bounding_radii(
        n: int, vp: np.ndarray, verts: np.ndarray, cen: np.ndarray
    ) -> np.ndarray:
        rad = np.zeros(int(n), dtype=float)
        counts = np.diff(np.asarray(vp, dtype=np.int64))
        if verts.size == 0 or counts.sum() == 0:
            return rad
        d = np.linalg.norm(verts - np.repeat(cen, counts, axis=0), axis=1)
        np.maximum.at(rad, np.repeat(np.arange(int(n)), counts), d)
        return rad

    @classmethod
    def from_backend(cls, arr: dict, wall_s: float = 0.0) -> FreeCells:
        n = int(arr["n_cells"])
        vp = np.asarray(arr["vert_ptrs"], dtype=np.int64)
        verts = np.asarray(arr["verts"], dtype=float)
        cen = np.asarray(arr["centroids"], dtype=float)
        rad = cls._bounding_radii(n, vp, verts, cen)
        return cls(
            n=n,
            cell_ids=np.asarray(arr["cell_ids"], dtype=np.int64),
            volume=np.asarray(arr["volumes"], dtype=float),
            centroid=cen,
            radius=rad,
            cell_ptr=np.asarray(arr["face_ptrs"], dtype=np.int64),
            face_normal=np.asarray(arr["face_normals"], dtype=float),
            face_rhs=np.asarray(arr["face_rhs"], dtype=float),
            face_area=np.asarray(arr["face_areas"], dtype=float),
            face_adjacent=np.asarray(arr["face_adjacent"], dtype=np.int64),
            face_vert_ptr=np.asarray(arr["face_vert_ptrs"], dtype=np.int64),
            face_verts=np.asarray(arr["face_verts"], dtype=np.int64),
            cell_vert_ptr=vp,
            cell_verts=verts,
            wall_s=wall_s,
        )

    def thin_ratio(self) -> np.ndarray:
        return thin_ratio_from_verts(self.cell_vert_ptr, self.cell_verts, self.n)


@dataclass
class ClipResult:
    free_volume: np.ndarray
    face_free_area: np.ndarray
    pair_ptr: np.ndarray
    pair_body: np.ndarray
    pair_volume: np.ndarray
    wall_s: float = 0.0

    @property
    def body_volume_taken(self) -> np.ndarray:
        return (
            np.add.reduceat(self.pair_volume, self.pair_ptr[:-1], dtype=float)
            if len(self.pair_volume)
            else np.zeros(len(self.pair_ptr) - 1)
        )


def free_cells(points: np.ndarray, weights: np.ndarray, domain_spec: dict) -> FreeCells:
    from laguerre_core.tessellation.tessellation_backend import (
        _load_geogram_compute_cells_arrays,
    )

    pts = np.ascontiguousarray(points, dtype=float)
    if len(pts) < 4:
        raise ValueError(
            f"free_cells needs >= 4 points for a 3D power diagram, got {len(pts)}"
        )
    t0 = time.time()
    arr = _load_geogram_compute_cells_arrays()(
        pts, np.ascontiguousarray(weights, dtype=float), domain_spec
    )
    if not arr or int(arr.get("n_cells", 0)) == 0:
        raise RuntimeError(
            f"geogram returned no cells for {len(pts)} points (degenerate point set); refusing to hand empty geometry to the clip/solver"
        )
    return FreeCells.from_backend(arr, wall_s=time.time() - t0)


def _csr_from_lists(lists: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lens = np.fromiter((len(v) for v in lists), dtype=np.int64, count=len(lists))
    ptr = np.zeros(len(lists) + 1, dtype=np.int64)
    np.cumsum(lens, out=ptr[1:])
    body = (np.concatenate(lists) if ptr[-1] else np.empty(0, np.int64)).astype(
        np.int64
    )
    return (ptr, body)


def clip_cells(
    free: FreeCells,
    obstacles: ObstacleSet,
    pairs: list[np.ndarray] | None = None,
    n_threads: int = 0,
) -> ClipResult:
    if pairs is None:
        pairs = obstacles.candidate_pairs(free.centroid, free.radius)
    pair_ptr, pair_body = _csr_from_lists(pairs)
    kernel = load_kernel()
    if obstacles.poly_fptr is None:
        poly_vptr = np.zeros(obstacles.n + 1, dtype=np.int64)
        poly_verts = np.zeros((0, 3), dtype=float)
        poly_fptr = np.zeros(obstacles.n + 1, dtype=np.int64)
        poly_faces = np.zeros(0, dtype=np.int64)
    else:
        poly_vptr = obstacles.poly_vptr
        poly_verts = obstacles.poly_verts
        poly_fptr = obstacles.poly_fptr
        poly_faces = obstacles.poly_faces_flat
    t0 = time.time()
    out = kernel.clip_cells(
        np.ascontiguousarray(free.cell_ptr, dtype=np.int64),
        np.ascontiguousarray(free.face_normal, dtype=float),
        np.ascontiguousarray(free.face_rhs, dtype=float),
        np.ascontiguousarray(free.face_vert_ptr, dtype=np.int64),
        np.ascontiguousarray(free.face_verts, dtype=np.int64),
        np.ascontiguousarray(free.cell_vert_ptr, dtype=np.int64),
        np.ascontiguousarray(free.cell_verts, dtype=float),
        np.ascontiguousarray(free.volume, dtype=float),
        np.ascontiguousarray(free.face_area, dtype=float),
        pair_ptr,
        pair_body,
        np.ascontiguousarray(obstacles.center, dtype=float),
        np.ascontiguousarray(obstacles.rot, dtype=float),
        np.ascontiguousarray(obstacles.semi, dtype=float),
        np.ascontiguousarray(obstacles.kind, dtype=np.int32),
        poly_vptr,
        poly_verts,
        poly_fptr,
        poly_faces,
        int(n_threads),
    )
    return ClipResult(
        free_volume=out["free_volume"],
        face_free_area=out["face_free_area"],
        pair_ptr=pair_ptr,
        pair_body=pair_body,
        pair_volume=out["pair_volume"],
        wall_s=time.time() - t0,
    )


def free_domain_target_scale(
    targets: np.ndarray,
    free_volume: np.ndarray,
    obstacles: ObstacleSet,
    domain_volume: float,
    domain_limits: np.ndarray | None = None,
    *,
    cut: bool | None = None,
) -> float:
    omega_free = float(domain_volume) - float(
        body_volume_in_domain(obstacles, domain_limits, cut=cut).sum()
    )
    return omega_free / float(np.asarray(targets, dtype=float).sum())


_OMEGA_CUT_ENV = "LAGUERRE_OMEGA_CUT"
_OMEGA_CUT_CACHE_ATTR = "_omega_cut_cache"
_BOX_EDGES = np.array(
    [
        [0, 1],
        [2, 3],
        [4, 5],
        [6, 7],
        [0, 2],
        [1, 3],
        [4, 6],
        [5, 7],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=np.int64,
)


def omega_cut_enabled() -> bool:
    raw = os.environ.get(_OMEGA_CUT_ENV)
    if raw is None:
        return True
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def box_domain_limits(domain_spec) -> np.ndarray | None:
    if domain_spec is None:
        return None
    try:
        kind = str(domain_spec.get("type", "box")).strip().lower()
        raw = domain_spec.get("limits")
    except AttributeError:
        return None
    if kind != "box" or raw is None:
        return None
    limits = np.asarray(raw, dtype=float)
    return limits if limits.shape == (3, 2) else None


def _box_planes(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.array(
        [
            [-1.0, 0, 0],
            [1.0, 0, 0],
            [0, -1.0, 0],
            [0, 1.0, 0],
            [0, 0, -1.0],
            [0, 0, 1.0],
        ]
    )
    d = np.array([-lo[0], hi[0], -lo[1], hi[1], -lo[2], hi[2]], dtype=float)
    return (n, d)


def _box_mesh(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    c = np.array(
        [[lo[k] if not i >> k & 1 else hi[k] for k in range(3)] for i in range(8)],
        dtype=float,
    )
    return (
        c,
        [
            [0, 1, 3, 2],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 3, 7, 5],
        ],
    )


def _polytope_volume_in_box(
    verts: np.ndarray,
    faces: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    tol: float = 1e-09,
) -> float | None:
    from scipy.spatial import ConvexHull, QhullError
    from laguerre_core.free_domain._reference import _mesh_edges

    v = np.asarray(verts, dtype=float)
    if len(v) < 4:
        return 0.0
    scale = max(
        float(np.ptp(np.vstack([v, lo[None, :], hi[None, :]]), axis=0).max()), 1e-09
    )
    atol = tol * scale
    pts: list[np.ndarray] = []
    inside_box = ((v >= lo - atol) & (v <= hi + atol)).all(axis=1)
    if inside_box.any():
        pts.append(v[inside_box])
    f = np.asarray(faces, dtype=np.int64)
    edges = (
        np.asarray(_mesh_edges(f.tolist()), dtype=np.int64)
        if len(f)
        else np.empty((0, 2), np.int64)
    )
    if len(edges):
        a, b = (v[edges[:, 0]], v[edges[:, 1]])
        for k in range(3):
            for plane in (lo[k], hi[k]):
                sa, sb = (a[:, k] - plane, b[:, k] - plane)
                hit = (sa > 0.0) != (sb > 0.0)
                if not hit.any():
                    continue
                t = (sa[hit] / (sa[hit] - sb[hit]))[:, None]
                q = a[hit] + t * (b[hit] - a[hit])
                q = q[((q >= lo - atol) & (q <= hi + atol)).all(axis=1)]
                if len(q):
                    pts.append(q)
    try:
        eq = ConvexHull(v).equations
    except QhullError:
        eq = None
    if eq is not None:
        n_b, d_b = (eq[:, :3], eq[:, 3])
        corners, _ = _box_mesh(lo, hi)
        inside_body = (corners @ n_b.T + d_b <= atol).all(axis=1)
        if inside_body.any():
            pts.append(corners[inside_body])
        ca, cb = (corners[_BOX_EDGES[:, 0]], corners[_BOX_EDGES[:, 1]])
        sa, sb = (ca @ n_b.T + d_b, cb @ n_b.T + d_b)
        for k in range(len(n_b)):
            hit = (sa[:, k] > 0.0) != (sb[:, k] > 0.0)
            if not hit.any():
                continue
            t = (sa[hit, k] / (sa[hit, k] - sb[hit, k]))[:, None]
            q = ca[hit] + t * (cb[hit] - ca[hit])
            q = q[((q >= lo - atol) & (q <= hi + atol)).all(axis=1)]
            q = q[(q @ n_b.T + d_b <= atol).all(axis=1)]
            if len(q):
                pts.append(q)
    cand = np.vstack([p for p in pts if len(p)]) if pts else np.empty((0, 3))
    if len(cand) < 4:
        return 0.0
    try:
        return float(ConvexHull(cand).volume)
    except QhullError:
        return None


def _ellipsoid_volume_in_box(
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> float | None:
    from scipy.integrate import quad
    from laguerre_core.free_domain._reference import (
        _cross_section,
        poly_disk_area,
        to_ball_frame,
    )

    n, d = _box_planes(lo, hi)
    corners, _faces = _box_mesh(lo, hi)
    semi = np.asarray(semi, dtype=float)
    m = (np.asarray(rot, dtype=float).T @ n.T).T * semi
    off = d - n @ np.asarray(center, dtype=float)
    y = to_ball_frame(corners, center, rot, semi)
    if (y * y).sum(axis=1).max() <= 1.0:
        return float(np.prod(hi - lo))
    z_lo = max(-1.0, float(y[:, 2].min()))
    z_hi = min(1.0, float(y[:, 2].max()))
    if z_hi - z_lo <= 1e-14:
        return 0.0
    kinks = {z_lo, z_hi}
    kinks.update((float(v) for v in y[:, 2] if z_lo < v < z_hi))
    ca, cb = (corners[_BOX_EDGES[:, 0]], corners[_BOX_EDGES[:, 1]])
    ya, yb = (
        to_ball_frame(ca, center, rot, semi),
        to_ball_frame(cb, center, rot, semi),
    )
    dv = yb - ya
    aa = (dv * dv).sum(axis=1)
    bb = 2.0 * (ya * dv).sum(axis=1)
    cc = (ya * ya).sum(axis=1) - 1.0
    disc = bb * bb - 4.0 * aa * cc
    for k in np.flatnonzero((disc > 0.0) & (aa > 1e-300)):
        root = np.sqrt(disc[k])
        for t in ((-bb[k] - root) / (2.0 * aa[k]), (-bb[k] + root) / (2.0 * aa[k])):
            if 0.0 <= t <= 1.0:
                z = float(ya[k][2] + t * dv[k][2])
                if z_lo < z < z_hi:
                    kinks.add(z)
    planar = (m[:, :2] ** 2).sum(axis=1)
    qa = m[:, 2] ** 2 + planar
    qb = -2.0 * off * m[:, 2]
    qc = off**2 - planar
    qdisc = qb * qb - 4.0 * qa * qc
    for k in np.flatnonzero((qdisc > 0.0) & (qa > 1e-300)):
        root = np.sqrt(qdisc[k])
        for z in ((-qb[k] - root) / (2.0 * qa[k]), (-qb[k] + root) / (2.0 * qa[k])):
            if z_lo < z < z_hi:
                kinks.add(float(z))
    m_xy, m_z = (m[:, :2], m[:, 2])

    def _slice(z: float) -> float:
        r = np.sqrt(max(0.0, 1.0 - z * z))
        if r <= 1e-15:
            return 0.0
        poly = _cross_section(m_xy, off - m_z * z, r)
        return poly_disk_area(poly, (0.0, 0.0), r) if len(poly) >= 3 else 0.0

    total, err = quad(
        _slice, z_lo, z_hi, points=sorted(kinks), epsabs=1e-15, epsrel=1e-12, limit=200
    )
    total *= float(np.prod(semi))
    if not np.isfinite(total) or err > 1e-09 * abs(total):
        return None
    return float(total)


def body_volume_in_domain(
    obstacles: ObstacleSet,
    limits: np.ndarray | None,
    *,
    cut: bool | None = None,
    info: dict | None = None,
) -> np.ndarray:
    nominal = np.asarray(obstacles.volume, dtype=float)
    if cut is None:
        cut = omega_cut_enabled()
    if not cut or limits is None:
        if info is not None:
            info.update(
                cut=bool(cut and limits is not None),
                n_cut=0,
                n_inside=0,
                n_fallback=0,
                cached=False,
            )
        return nominal
    box = np.asarray(limits, dtype=float)
    if box.shape != (3, 2):
        raise ValueError(f"limits must be (3, 2), got {box.shape}")
    lo, hi = (box[:, 0].copy(), box[:, 1].copy())
    if not (hi > lo).all():
        raise ValueError("limits must have hi > lo on every axis")
    key = box.tobytes()
    cache = getattr(obstacles, _OMEGA_CUT_CACHE_ATTR, None)
    if not isinstance(cache, dict):
        cache = {}
        try:
            setattr(obstacles, _OMEGA_CUT_CACHE_ATTR, cache)
        except AttributeError:
            cache = None
    if cache is not None and key in cache:
        out, cached_info = cache[key]
        if info is not None:
            info.update(cached_info)
            info["cached"] = True
        return out.copy()
    out = nominal.copy()
    n_cut = n_inside = n_fallback = 0
    for j in range(int(obstacles.n)):
        mesh: tuple[np.ndarray, np.ndarray] | None = None
        if int(obstacles.kind[j]) == 1:
            mesh = obstacles.body_mesh(j)
            bound_lo, bound_hi = (mesh[0].min(axis=0), mesh[0].max(axis=0))
        else:
            half = np.abs(obstacles.rot[j]) @ np.asarray(obstacles.semi[j], dtype=float)
            center = np.asarray(obstacles.center[j], dtype=float)
            bound_lo, bound_hi = (center - half, center + half)
        if (bound_lo >= lo).all() and (bound_hi <= hi).all():
            n_inside += 1
            continue
        if mesh is not None:
            value = _polytope_volume_in_box(mesh[0], mesh[1], lo, hi)
        else:
            value = _ellipsoid_volume_in_box(
                obstacles.center[j], obstacles.rot[j], obstacles.semi[j], lo, hi
            )
        if value is None:
            n_fallback += 1
            continue
        out[j] = value
        n_cut += 1
    measured = {
        "cut": True,
        "n_cut": n_cut,
        "n_inside": n_inside,
        "n_fallback": n_fallback,
    }
    if cache is not None:
        cache[key] = (out, dict(measured))
    if info is not None:
        info.update(measured)
        info["cached"] = False
    return out.copy()
