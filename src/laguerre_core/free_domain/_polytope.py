from __future__ import annotations
import numpy as np

__all__ = [
    "pack_meshes",
    "mesh_volume",
    "mesh_area",
    "mesh_planes",
    "unique_face_planes",
    "minkowski_blend",
    "world_vertices",
    "world_halfspaces",
    "inside",
    "point_distance",
    "radial_function",
    "surface_samples",
    "bounding_radius",
]


def _tri_arrays(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=float)[np.asarray(faces, dtype=np.int64)]
    if v.ndim != 3 or v.shape[1:] != (3, 3):
        raise ValueError("faces must be triangles into verts")
    return v


def mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    t = _tri_arrays(verts, faces)
    return float(
        abs(
            np.einsum(
                "fi,fi->f", t[:, 0], np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ).sum()
            / 6.0
        )
    )


def mesh_area(verts: np.ndarray, faces: np.ndarray) -> float:
    t = _tri_arrays(verts, faces)
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return float(0.5 * np.linalg.norm(cr, axis=1).sum())


def mesh_planes(
    verts: np.ndarray, faces: np.ndarray, origin: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    t = _tri_arrays(verts, faces)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1)
    if np.any(ln <= 0.0):
        raise ValueError("degenerate triangle in the polytope mesh")
    n = n / ln[:, None]
    d = np.einsum("fi,fi->f", n, t[:, 0])
    o = (
        np.asarray(verts, dtype=float).mean(axis=0)
        if origin is None
        else np.asarray(origin, dtype=float)
    )
    flip = n @ o - d > 0.0
    n[flip] *= -1.0
    d[flip] *= -1.0
    return (n, d)


def unique_face_planes(
    verts: np.ndarray, faces: np.ndarray, decimals: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n, d = mesh_planes(v, f)
    tri = v[f]
    a = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    key = np.round(np.hstack([n, d[:, None]]), int(decimals))
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    tri_face = np.asarray(inv, dtype=np.int64).reshape(-1)
    area = np.zeros(len(uniq), dtype=float)
    np.add.at(area, tri_face, a)
    return (uniq[:, :3], uniq[:, 3], area, tri_face)


def minkowski_blend(
    verts_a: np.ndarray, verts_b: np.ndarray, f: float
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import ConvexHull

    a = np.asarray(verts_a, dtype=float)
    b = np.asarray(verts_b, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 3 or (b.shape[1] != 3):
        raise ValueError(
            f"minkowski_blend needs (N,3) vertex sets, got {a.shape} and {b.shape}"
        )
    t = float(f)
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"minkowski_blend: f must be in [0, 1], got {t}")
    a = a[ConvexHull(a).vertices]
    b = b[ConvexHull(b).vertices]
    pts = (((1.0 - t) * a)[:, None, :] + (t * b)[None, :, :]).reshape(-1, 3)
    hull = ConvexHull(pts)
    verts_out = np.asarray(hull.points[hull.vertices], dtype=float)
    remap = -np.ones(len(hull.points), dtype=np.int64)
    remap[hull.vertices] = np.arange(len(hull.vertices))
    faces_out = remap[np.asarray(hull.simplices, dtype=np.int64)]
    tri = verts_out[faces_out]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    flip = np.einsum("ij,ij->i", nrm, tri.mean(axis=1) - verts_out.mean(axis=0)) < 0.0
    faces_out[flip] = faces_out[flip][:, ::-1]
    return (verts_out, faces_out)


def world_vertices(
    verts: np.ndarray, center: np.ndarray, rot: np.ndarray, semi: np.ndarray
) -> np.ndarray:
    u = np.asarray(verts, dtype=float) * np.asarray(semi, dtype=float)[None, :]
    return u @ np.asarray(rot, dtype=float).T + np.asarray(center, dtype=float)


def world_halfspaces(
    verts: np.ndarray,
    faces: np.ndarray,
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_u, d_u = mesh_planes(verts, faces)
    nw = n_u / np.asarray(semi, dtype=float)[None, :] @ np.asarray(rot, dtype=float).T
    ln = np.linalg.norm(nw, axis=1)
    n = nw / ln[:, None]
    d = d_u / ln + n @ np.asarray(center, dtype=float)
    return (n, d)


def bounding_radius(verts_w: np.ndarray, center: np.ndarray) -> float:
    return float(
        np.linalg.norm(
            np.asarray(verts_w, dtype=float) - np.asarray(center, dtype=float), axis=1
        ).max()
    )


def inside(
    points: np.ndarray, normals: np.ndarray, offsets: np.ndarray, tol: float = 0.0
) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    return (
        p @ np.asarray(normals, dtype=float).T
        <= np.asarray(offsets, dtype=float)[None, :] + tol
    ).all(axis=1)


def _closest_points_on_triangles(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=float)
    if t.ndim == 2:
        a, b, c = (np.broadcast_to(t[k], p.shape) for k in range(3))
    else:
        a, b, c = (t[:, 0], t[:, 1], t[:, 2])
    ab, ac = (b - a, c - a)
    ap = p - a
    d1 = np.einsum("ij,ij->i", ap, ab)
    d2 = np.einsum("ij,ij->i", ap, ac)
    bp = p - b
    d3 = np.einsum("ij,ij->i", bp, ab)
    d4 = np.einsum("ij,ij->i", bp, ac)
    cp = p - c
    d5 = np.einsum("ij,ij->i", cp, ab)
    d6 = np.einsum("ij,ij->i", cp, ac)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    out = np.empty_like(p)
    m = (d1 <= 0.0) & (d2 <= 0.0)
    out[m] = a[m]
    m = (d3 >= 0.0) & (d4 <= d3)
    out[m] = b[m]
    m = (d6 >= 0.0) & (d5 <= d6)
    out[m] = c[m]
    m = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if m.any():
        v = d1[m] / (d1[m] - d3[m])
        out[m] = a[m] + v[:, None] * ab[m]
    m = (va <= 0.0) & (d4 - d3 >= 0.0) & (d5 - d6 >= 0.0)
    if m.any():
        w = (d4[m] - d3[m]) / (d4[m] - d3[m] + (d5[m] - d6[m]))
        out[m] = b[m] + w[:, None] * (c - b)[m]
    m = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if m.any():
        w = d2[m] / (d2[m] - d6[m])
        out[m] = a[m] + w[:, None] * ac[m]
    m = (va >= 0.0) & (vb >= 0.0) & (vc >= 0.0) & (denom != 0.0)
    if m.any():
        den = denom[m]
        v = vb[m] / den
        w = vc[m] / den
        out[m] = a[m] + v[:, None] * ab[m] + w[:, None] * ac[m]
    return out


def point_distance(
    points: np.ndarray,
    verts_w: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    *,
    center: np.ndarray | None = None,
    at_least: float | None = None,
) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    if normals is None or offsets is None or len(normals) != len(faces):
        normals, offsets = mesh_planes(verts_w, faces, origin=center)
    out = np.zeros(len(p), dtype=float)
    if not len(p):
        return out
    s = p @ normals.T - offsets[None, :]
    loose = s.max(axis=1)
    outside = loose > 0.0
    if at_least is not None:
        outside &= loose < float(at_least)
    idx = np.flatnonzero(outside)
    out[loose >= 0.0] = 0.0
    if at_least is not None:
        out[loose >= float(at_least)] = loose[loose >= float(at_least)]
    if not len(idx):
        return out
    tri = _tri_arrays(verts_w, faces)
    row, fac = np.nonzero(s[idx] > 0.0)
    q = _closest_points_on_triangles(p[idx[row]], tri[fac])
    best = np.full(len(idx), np.inf)
    np.minimum.at(best, row, np.linalg.norm(p[idx[row]] - q, axis=1))
    out[idx] = best
    return out


def radial_function(
    directions: np.ndarray,
    verts_w: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray | None = None,
) -> np.ndarray:
    u = np.asarray(directions, dtype=float)
    u = u / np.linalg.norm(u, axis=1, keepdims=True)
    o = (
        np.asarray(verts_w, dtype=float).mean(axis=0)
        if origin is None
        else np.asarray(origin, dtype=float)
    )
    n, d = mesh_planes(verts_w, faces, origin=o)
    dot = u @ n.T
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(
            dot > 1e-12, (d - n @ o)[None, :] / np.where(dot > 1e-12, dot, 1.0), np.inf
        )
    return t.min(axis=1)


def surface_samples(
    verts_w: np.ndarray, faces: np.ndarray, n_per_face: int = 8, seed: int = 0
) -> np.ndarray:
    t = _tri_arrays(verts_w, faces)
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    n_f = len(t)
    counts = np.maximum(
        2, np.ceil(n_per_face * area / max(area.mean(), 1e-30)).astype(int)
    )
    rng = np.random.default_rng(int(seed))
    total = int(counts.sum())
    fid = np.repeat(np.arange(n_f), counts)
    r1 = np.sqrt(rng.random(total))
    r2 = rng.random(total)
    a, b, c = (t[fid, 0], t[fid, 1], t[fid, 2])
    w0 = (1.0 - r1)[:, None]
    return w0 * a + (r1 * (1.0 - r2))[:, None] * b + (r1 * r2)[:, None] * c


def pack_meshes(meshes) -> dict:
    vptr = [0]
    fptr = [0]
    verts: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    for v, f in meshes:
        v = np.asarray(v, dtype=float).reshape(-1, 3)
        f = np.asarray(f, dtype=np.int64).reshape(-1, 3)
        if len(v) == 0 or len(f) == 0:
            raise ValueError("every polytope body needs vertices and triangles")
        verts.append(v)
        faces.append(f + vptr[-1])
        vptr.append(vptr[-1] + len(v))
        fptr.append(fptr[-1] + len(f))
    return {
        "poly_vptr": np.asarray(vptr, dtype=np.int64),
        "poly_verts": np.vstack(verts) if verts else np.zeros((0, 3), dtype=float),
        "poly_fptr": np.asarray(fptr, dtype=np.int64),
        "poly_faces": np.vstack(faces) if faces else np.zeros((0, 3), dtype=np.int64),
    }
