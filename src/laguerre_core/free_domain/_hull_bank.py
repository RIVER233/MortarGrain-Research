from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
from laguerre_core.free_domain._hull import MorphologyHull
from laguerre_core.free_domain._polytope import mesh_planes

__all__ = ["HullBank", "bank_from_cells", "bank_from_points", "offset_polytope"]


@dataclass
class HullBank:
    vertices: list[np.ndarray]
    elongation: np.ndarray
    flatness: np.ndarray
    sphericity: np.ndarray
    n_faces: np.ndarray
    max_face_share: np.ndarray

    def __len__(self) -> int:
        return len(self.vertices)


def _entry(points: np.ndarray) -> dict | None:
    p = np.asarray(points, dtype=float)
    p = p - p.mean(axis=0)
    try:
        hull = ConvexHull(p)
    except QhullError:
        return None
    if hull.volume <= 0.0 or len(hull.vertices) < 6:
        return None
    cov = p.T @ p
    _, vec = np.linalg.eigh(cov)
    rot = vec[:, ::-1]
    q = p @ rot
    q = q * (1.0 / float(hull.volume)) ** (1.0 / 3.0)
    try:
        h2 = ConvexHull(q)
    except QhullError:
        return None
    tri = h2.points[h2.simplices]
    a = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    ext = np.sort(q.max(axis=0) - q.min(axis=0))[::-1]
    if ext[1] <= 0.0 or ext[2] <= 0.0:
        return None
    return {
        "vertices": q - q.mean(axis=0),
        "elongation": float(ext[0] / ext[1]),
        "flatness": float(ext[1] / ext[2]),
        "sphericity": float((36.0 * np.pi * h2.volume**2) ** (1.0 / 3.0) / h2.area),
        "n_faces": int(len(h2.simplices)),
        "max_face_share": float(a.max() / a.sum()),
    }


def _bank(entries: list[dict]) -> HullBank:
    if not entries:
        raise ValueError("no usable cell in the bank")
    return HullBank(
        vertices=[e["vertices"] for e in entries],
        elongation=np.array([e["elongation"] for e in entries]),
        flatness=np.array([e["flatness"] for e in entries]),
        sphericity=np.array([e["sphericity"] for e in entries]),
        n_faces=np.array([e["n_faces"] for e in entries]),
        max_face_share=np.array([e["max_face_share"] for e in entries]),
    )


def bank_from_cells(
    verts: np.ndarray, ptr: np.ndarray, *, max_cells: int = 8000, seed: int = 0
) -> HullBank:
    rng = np.random.default_rng(int(seed))
    n = len(ptr) - 1
    pick = rng.choice(n, size=min(int(max_cells), n), replace=False)
    entries = []
    for i in pick:
        e = _entry(np.asarray(verts, dtype=float)[int(ptr[i]) : int(ptr[i + 1])])
        if e is not None:
            entries.append(e)
    return _bank(entries)


def bank_from_points(points: np.ndarray, box: float, *, seed: int = 0) -> HullBank:
    from scipy.spatial import Voronoi

    vor = Voronoi(np.asarray(points, dtype=float))
    entries = []
    for reg in vor.regions:
        if len(reg) < 4 or -1 in reg:
            continue
        e = _entry(vor.vertices[reg])
        if e is not None:
            entries.append(e)
    return _bank(entries)


def _mapped(
    entry: np.ndarray, volume: float, elongation: float, flatness: float
) -> np.ndarray:
    ext = entry.max(axis=0) - entry.min(axis=0)
    order = np.argsort(ext)[::-1]
    e, f = (max(float(elongation), 1.0), max(float(flatness), 1.0))
    k = (float(volume) * float(ext.prod()) * f / e) ** (1.0 / 3.0)
    target = np.array([e * k, k, k / f])
    scale = np.empty(3)
    scale[order] = target / ext[order]
    return entry * scale[None, :]


def _stats(points: np.ndarray) -> tuple[float, float]:
    hull = ConvexHull(points)
    psi = float((36.0 * np.pi * hull.volume**2) ** (1.0 / 3.0) / hull.area)
    return (float(hull.volume), psi)


def hull_from_bank(
    bank: HullBank,
    volume: float,
    elongation: float,
    flatness: float,
    sphericity: float | None = None,
    *,
    n_candidates: int = 64,
    envelope_ratio: float = 1.1,
) -> MorphologyHull:
    from laguerre_core.surface_texture._body_envelope import body_semi_axes

    e0, f0 = (max(float(elongation), 1.0), max(float(flatness), 1.0))
    cost = np.abs(np.log(np.maximum(bank.elongation, 1e-06) / e0)) + np.abs(
        np.log(np.maximum(bank.flatness, 1e-06) / f0)
    )
    cand = np.argsort(cost)[: max(1, int(n_candidates))]
    best: tuple[float, int, np.ndarray, float, float] | None = None
    for i in cand:
        pts = _mapped(bank.vertices[int(i)], volume, e0, f0)
        vol, psi = _stats(pts)
        err = 0.0 if sphericity is None else abs(psi - float(sphericity))
        if best is None or err < best[0]:
            best = (err, int(i), pts, vol, psi)
    assert best is not None
    _, entry_i, pts, vol, psi = best
    hull = ConvexHull(pts)
    verts = np.asarray(hull.points[hull.vertices], dtype=float)
    remap = -np.ones(len(hull.points), dtype=np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces = remap[hull.simplices]
    centro = verts.mean(axis=0)
    verts = verts - centro
    semi = body_semi_axes(vol, e0, f0)
    ratio = float(np.max(np.linalg.norm(verts / semi[None, :], axis=1)))
    ext = np.sort(verts.max(axis=0) - verts.min(axis=0))[::-1]
    return MorphologyHull(
        vertices=verts,
        faces=np.asarray(faces, dtype=np.int64),
        volume=float(vol),
        area=float(hull.area),
        sphericity=float(psi),
        elongation=float(ext[0] / ext[1]),
        flatness=float(ext[1] / ext[2]),
        envelope_ratio_required=ratio,
        reached=bool(sphericity is None or abs(psi - float(sphericity)) < 0.02),
        feasible=bool(ratio <= float(envelope_ratio)),
        n_vertices=int(len(verts)),
        amplitude=0.0,
        target={
            "volume": float(volume),
            "elongation": e0,
            "flatness": f0,
            "sphericity": None if sphericity is None else float(sphericity),
            "source": "laguerre-bank",
            "bank_entry": int(entry_i),
            "bank_faces": int(bank.n_faces[entry_i]),
            "bank_max_face_share": float(bank.max_face_share[entry_i]),
        },
    )


def _offset_vertices_enumeration(n: np.ndarray, d: np.ndarray) -> np.ndarray:
    f = len(n)
    idx = np.array(
        [(i, j, k) for i in range(f) for j in range(i + 1, f) for k in range(j + 1, f)],
        dtype=np.int64,
    )
    a = np.stack([n[idx[:, 0]], n[idx[:, 1]], n[idx[:, 2]]], axis=1)
    b = np.stack([d[idx[:, 0]], d[idx[:, 1]], d[idx[:, 2]]], axis=1)
    det = np.linalg.det(a)
    ok = np.abs(det) > 1e-12
    if not ok.any():
        raise ValueError("degenerate polytope: no triple of planes intersects")
    x = np.empty((len(idx), 3))
    x[ok] = np.linalg.solve(a[ok], b[ok][..., None])[..., 0]
    x = x[ok]
    keep = np.empty(len(x), dtype=bool)
    step = max(1, int(5000000.0 // max(f, 1)))
    for s0 in range(0, len(x), step):
        blk = x[s0 : s0 + step]
        keep[s0 : s0 + step] = (blk @ n.T <= d[None, :] + 1e-09).all(axis=1)
    return x[keep]


def _offset_vertices(n: np.ndarray, d: np.ndarray, interior: np.ndarray) -> np.ndarray:
    try:
        hs = HalfspaceIntersection(
            np.column_stack([n, -np.asarray(d, dtype=float)]), interior
        )
        x = np.asarray(hs.intersections, dtype=float)
        if len(x) >= 4:
            return x
    except (QhullError, ValueError):
        pass
    return _offset_vertices_enumeration(n, d)


def offset_polytope(
    verts: np.ndarray, faces: np.ndarray, t: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    from laguerre_core.free_domain._polytope import unique_face_planes

    n, d = mesh_planes(verts, faces)
    t_arr = np.asarray(t, dtype=float)
    if t_arr.ndim == 0:
        d = d + float(t_arr)
    else:
        _, _, _, tri_face = unique_face_planes(verts, faces)
        if t_arr.shape != (int(tri_face.max()) + 1,):
            raise ValueError(
                f"per-face offsets must have shape ({int(tri_face.max()) + 1},), got {t_arr.shape}"
            )
        if np.any(t_arr < 0.0):
            raise ValueError(
                "per-face offsets must be >= 0 (a negative one cuts the hull)"
            )
        d = d + t_arr[tri_face]
    x = _offset_vertices(n, d, np.asarray(verts, dtype=float).mean(axis=0))
    hull = ConvexHull(x)
    remap = -np.ones(len(hull.points), dtype=np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    verts_out = np.asarray(hull.points[hull.vertices], dtype=float)
    faces_out = remap[np.asarray(hull.simplices, dtype=np.int64)]
    tri = verts_out[faces_out]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    outward = np.einsum("ij,ij->i", nrm, tri.mean(axis=1) - verts_out.mean(axis=0))
    flip = outward < 0.0
    faces_out[flip] = faces_out[flip][:, ::-1]
    return (verts_out, faces_out)
