from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree

CHUNK = 1024


def obstacles_from_result(z):
    from laguerre_core.free_domain import ObstacleSet

    hv = np.asarray(z["hull_verts"], float)
    hp = np.asarray(z["hull_vptr"], np.int64)
    hf = np.asarray(z["hull_faces"], np.int64)
    fp = np.asarray(z["hull_fptr"], np.int64)
    center = np.asarray(z["body_center"], float)
    rot = np.asarray(z["body_rot"], float)
    semi = np.asarray(z["body_semi"], float)
    n = len(center)
    if len(hp) - 1 != n or len(fp) - 1 != n:
        raise SystemExit(
            f"hull_vptr/fptr and body_center counts differ ({len(hp) - 1}/{len(fp) - 1} vs {n}) -- obstacle rows cannot be aligned"
        )
    unit = hv / np.repeat(semi, np.diff(hp), axis=0)
    env = np.array(
        [float(np.linalg.norm(unit[hp[j] : hp[j + 1]], axis=1).max()) for j in range(n)]
    )
    obs = ObstacleSet(
        center=center,
        rot=rot,
        semi=semi,
        poly_vptr=hp,
        poly_verts=unit,
        poly_fptr=fp,
        poly_faces=hf,
        poly_envelope=env,
    )
    got, want = (float(obs.volume.sum()), obstacle_volume(z))
    if abs(got - want) > 1e-06 * max(want, 1.0):
        raise SystemExit(
            f"Rebuilt obstacle volume {got:.6f} != Σ|hull_verts| {want:.6f} -- unit-box conversion is wrong (u = hull_verts / semi?)"
        )
    return obs


def obstacle_halfspaces(
    z,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    from scipy.spatial import ConvexHull

    hv = np.asarray(z["hull_verts"], float)
    hp = np.asarray(z["hull_vptr"], np.int64)
    rot = np.asarray(z["body_rot"], float)
    cen = np.asarray(z["body_center"], float)
    ns, ds, rad = ([], [], np.empty(len(hp) - 1))
    for j in range(len(hp) - 1):
        w = hv[hp[j] : hp[j + 1]] @ rot[j].T + cen[j]
        h = ConvexHull(w)
        ns.append(np.asarray(h.equations[:, :3], float))
        ds.append(-np.asarray(h.equations[:, 3], float))
        rad[j] = float(np.linalg.norm(w - cen[j], axis=1).max())
    return (ns, ds, cen, rad)


def obstacle_volume(z) -> float:
    hv = np.asarray(z["hull_verts"], float)
    hp = np.asarray(z["hull_vptr"], np.int64)
    hf = np.asarray(z["hull_faces"], np.int64)
    fp = np.asarray(z["hull_fptr"], np.int64)
    tot = 0.0
    for j in range(len(hp) - 1):
        v = hv[hp[j] : hp[j + 1]]
        f = hf[fp[j] : fp[j + 1]] - hp[j]
        a, b, c = (v[f[:, 0]], v[f[:, 1]], v[f[:, 2]])
        tot += float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))
    return tot


def penetration_report(
    art, z, *, film_mm: float | None = None, chunk: int = CHUNK, log=None
) -> dict:
    import laguerre_core.chain._fine_artifact as fa

    ns, ds, ocen, orad = obstacle_halfspaces(z)
    sel = np.flatnonzero(art.delivered)
    nf = len(sel)
    rmax_all = float(np.asarray(art.radii, np.float32)[sel].max())
    for i, (v, _f) in (art.native_meshes or {}).items():
        rmax_all = max(
            rmax_all, float(np.linalg.norm(v - art.centroids[i], axis=1).max())
        )
    search = float(orad.max() + rmax_all)
    tree = cKDTree(ocen)
    pen = np.zeros(nf)
    frac_in = np.zeros(nf)
    hit_j = np.full(nf, -1, np.int64)
    n_hit = np.zeros(nf, np.int64)
    cen_in = np.zeros(nf, bool)
    for s in range(0, nf, chunk):
        e = min(nf, s + chunk)
        for bi, row in enumerate(sel[s:e]):
            vertices, _faces = fa.mesh_at(art, int(row))
            mean = vertices.mean(axis=0)
            rmax = float(np.linalg.norm(vertices - mean, axis=1).max())
            best, bj, bfrac = (0.0, -1, 0.0)
            nhit, c_in = (0, False)
            for j in tree.query_ball_point(mean, search):
                if np.linalg.norm(mean - ocen[j]) > orad[j] + rmax:
                    continue
                P = vertices @ ns[j].T
                f = (P - ds[j]).max(axis=1)
                n_in = int((f < -1e-08).sum())
                if not n_in:
                    continue
                nhit += 1
                depth = float(-f.min())
                if depth > best:
                    best, bj, bfrac = (depth, int(j), n_in / len(vertices))
                    c_in = bool((P.mean(axis=0) - ds[j]).max() < 0)
            k = s + bi
            pen[k], frac_in[k] = (best, bfrac)
            hit_j[k], n_hit[k], cen_in[k] = (bj, nhit, c_in)
        if log is not None and s and (s // chunk % 20 == 0):
            log(f"  penetration criterion {e}/{nf}")
    vol = np.asarray(art.volume, float)[sel]
    v_in = float((frac_in * vol).sum())
    pos = pen[pen > 0]
    out = {
        "n_fine_delivered": int(nf),
        "n_fine_inside_obstacle": int((pen > 0).sum()),
        "frac_fine_inside_obstacle": float((pen > 0).mean()),
        "pen_mm_p50": float(np.median(pos)) if len(pos) else 0.0,
        "pen_mm_p95": float(np.percentile(pos, 95)) if len(pos) else 0.0,
        "pen_mm_max": float(pen.max()),
        "n_center_inside": int(cen_in.sum()),
        "interpenetrated_volume_mm3": v_in,
        "fine_volume_mm3": float(vol.sum()),
        "interpenetrated_pct_of_fine_material": float(
            100 * v_in / max(vol.sum(), 1e-30)
        ),
        "n_obstacles_touched": int(len(np.unique(hit_j[hit_j >= 0]))),
        "n_obstacles": int(len(ns)),
        "criterion": "obstacle = hull_verts @ R.T + center (convex, world frame, no α/envelope); penetration depth = −min_v max_k(n_k·v − d_k), >0 <=> some vertex is inside the obstacle",
    }
    if film_mm is not None:
        out["film_mm"] = float(film_mm)
        out["n_deeper_than_film"] = int((pen > float(film_mm)).sum())
    out["_per_body"] = {
        "pen_mm": pen,
        "inside_vertex_frac": frac_in,
        "obstacle_index": hit_j,
        "n_obstacles_touched": n_hit,
        "center_inside": cen_in,
    }
    return out
