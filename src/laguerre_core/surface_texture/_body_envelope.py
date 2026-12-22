from __future__ import annotations
import numpy as np


def random_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & 4294967295)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def body_semi_axes(
    volume: float,
    elongation: float,
    flatness: float,
    kappa: float = 1.0,
    inflate: float = 1.0,
) -> np.ndarray:
    e = max(float(elongation) * float(kappa), 1.0)
    f = max(float(flatness) * float(kappa), 1.0)
    a3 = (3.0 * float(volume) / (4.0 * np.pi * e * f * f)) ** (1.0 / 3.0)
    return np.array([e * f * a3, f * a3, a3]) * float(inflate)


def body_radial(
    directions: np.ndarray,
    volume: float,
    elongation: float,
    flatness: float,
    kappa: float = 1.0,
    inflate: float = 1.0,
    seed: int = 0,
    rot: np.ndarray | None = None,
) -> np.ndarray:
    dirs = np.asarray(directions, dtype=float)
    semi = body_semi_axes(volume, elongation, flatness, kappa, inflate)
    if rot is None:
        rot = random_rotation(seed)
    else:
        rot = np.asarray(rot, dtype=float)
    u_local = dirs @ rot
    return 1.0 / np.sqrt((u_local**2 / semi[None, :] ** 2).sum(axis=1))


def make_body(
    center: np.ndarray,
    volume: float,
    elongation: float,
    flatness: float,
    kappa: float = 1.0,
    inflate: float = 1.0,
    seed: int = 0,
    rot: np.ndarray | None = None,
) -> dict:
    semi = body_semi_axes(volume, elongation, flatness, kappa, inflate)
    rot = random_rotation(seed) if rot is None else np.asarray(rot, dtype=float)
    return {
        "center": np.asarray(center, dtype=float),
        "semi": semi,
        "rot": rot,
        "volume": float(volume),
        "inv_semi2": 1.0 / semi**2,
    }


def ray_to_body(directions: np.ndarray, origin: np.ndarray, body: dict) -> np.ndarray:
    d = np.asarray(directions, dtype=float)
    o = np.asarray(origin, dtype=float) - body["center"]
    o_l = body["rot"].T @ o
    d_l = d @ body["rot"]
    a = (d_l**2 * body["inv_semi2"][None, :]).sum(axis=1)
    b = 2.0 * (o_l[None, :] * d_l * body["inv_semi2"][None, :]).sum(axis=1)
    c = (o_l**2 * body["inv_semi2"]).sum() - 1.0
    disc = b**2 - 4.0 * a * c
    out = np.full(len(d), np.inf)
    m = (disc > 0.0) & (a > 1e-15)
    if m.any():
        sq = np.sqrt(disc[m])
        t1 = (-b[m] - sq) / (2.0 * a[m])
        t2 = (-b[m] + sq) / (2.0 * a[m])
        t = np.where(t1 > 0.0, t1, np.where(t2 > 0.0, t2, np.inf))
        out[m] = t
    if c < 0.0:
        out[:] = 0.0
    return out


def body_envelope_radii(
    directions: np.ndarray,
    own: dict,
    neighbors: list[dict] | None = None,
    film: float = 0.0,
) -> np.ndarray:
    dirs = np.asarray(directions, dtype=float)
    u_local = dirs @ own["rot"]
    r = 1.0 / np.sqrt((u_local**2 / own["semi"][None, :] ** 2).sum(axis=1))
    for nb in neighbors or ():
        t = ray_to_body(dirs, own["center"], nb) - float(film)
        r = np.minimum(r, np.maximum(t, 0.0))
    return r


def make_poly_body(
    origin: np.ndarray, verts: np.ndarray, faces: np.ndarray, *, film: float = 0.0
) -> dict:
    from laguerre_core.free_domain._polytope import mesh_planes

    o = np.asarray(origin, dtype=float)
    V = np.asarray(verts, dtype=float)
    n, d = mesh_planes(V, np.asarray(faces, dtype=np.int64), origin=o)
    return {
        "center": o,
        "normals": n,
        "offsets": d,
        "film": float(film),
        "reach": float(np.linalg.norm(V - o, axis=1).max()),
    }


def bare_poly_body(own: dict, film: float | None = None) -> dict:
    t = own["film"] if film is None else float(film)
    return {
        "center": own["center"],
        "normals": own["normals"],
        "offsets": own["offsets"] - t,
        "film": 0.0,
    }


def poly_radial(
    directions: np.ndarray, body: dict, origin: np.ndarray | None = None
) -> np.ndarray:
    dirs = np.asarray(directions, dtype=float)
    o = np.asarray(body["center"] if origin is None else origin, dtype=float)
    n, d = (body["normals"], body["offsets"])
    gap = d - n @ o
    dot = dirs @ n.T
    pos, neg = (dot > 1e-12, dot < -1e-12)
    t_exit = np.where(pos, gap[None, :] / np.where(pos, dot, 1.0), np.inf).min(axis=1)
    t_entry = np.where(neg, gap[None, :] / np.where(neg, dot, -1.0), -np.inf).max(
        axis=1
    )
    if poly_contains(o[None, :], body)[0]:
        return np.maximum(t_exit, 0.0)
    hit = (t_entry <= t_exit) & (t_entry > 0.0)
    return np.where(hit, t_entry, np.inf)


def poly_contains(points: np.ndarray, body: dict, tol: float = 1e-09) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(points, dtype=float))
    return np.all(pts @ body["normals"].T <= body["offsets"][None, :] + tol, axis=1)


def poly_envelope_radii(
    directions: np.ndarray,
    own: dict,
    neighbors: list[dict] | None = None,
    *,
    obstacles_disjoint: bool = False,
) -> np.ndarray:
    dirs = np.asarray(directions, dtype=float)
    r = poly_radial(dirs, own)
    if obstacles_disjoint:
        if neighbors:
            raise ValueError(
                "obstacles_disjoint=True but neighbour bodies were passed — pass one or the other: the theorem needs no neighbour list."
            )
        return r
    for nb in neighbors or ():
        if poly_contains(own["center"][None, :], nb)[0]:
            raise ValueError(
                "obstacle bound: a particle centre lies INSIDE a neighbour obstacle — the placement's obstacle-disjointness certificate (C2) is violated, so no bound can be certified. Refusing to return a silent zero (the former silent-zero failure mode)."
            )
        cut = poly_radial(dirs, nb, origin=own["center"])
        if np.any(cut < r - 1e-09):
            raise ValueError(
                "obstacle bound: a neighbour obstacle cuts the own bound, so the obstacles are NOT disjoint — the placement certificate is false and the delivered surface would leave its certified room. Refusing to continue."
            )
        r = np.minimum(r, cut)
    if not np.all(np.isfinite(r)):
        raise ValueError(
            "obstacle bound: non-finite radius — the particle's own obstacle does not contain its centre"
        )
    return r


def build_poly_neighborhood(
    obstacles: list[dict], centers: np.ndarray, *, margin: float = 1.5
) -> list[list[dict]]:
    from scipy.spatial import cKDTree

    centers = np.asarray(centers, dtype=float)
    reach = np.array([float(o["reach"]) for o in obstacles])
    tree = cKDTree(centers)
    out: list[list[dict]] = []
    for i, _o in enumerate(obstacles):
        rad = float(reach[i] + reach.max() + float(margin))
        out.append(
            [obstacles[j] for j in tree.query_ball_point(centers[i], rad) if j != i]
        )
    return out


def build_neighborhood(
    aggregate_pack,
    targets: dict,
    selected_ids,
    kappa: float = 1.0,
    inflate: float = 1.0,
    film: float = 0.085,
    search_margin: float = 1.5,
    rot_by_id: dict | None = None,
) -> dict:
    from scipy.spatial import cKDTree

    centers, vols, ids = ([], [], [])
    for aid in aggregate_pack.aggregate_ids:
        rec = aggregate_pack.aggregate(aid)
        if rec.representation != "single" or not rec.cell_keys:
            continue
        key = rec.cell_keys[0]
        cell = aggregate_pack.cell(key.cell_id, block_id=key.block_id)
        cen = cell.get("centroid")
        if cen is None:
            continue
        centers.append(np.asarray(cen, dtype=float))
        vols.append(float(rec.material_volume))
        ids.append(int(aid))
    if not ids:
        return {}
    centers = np.asarray(centers)
    vols = np.asarray(vols)
    tree = cKDTree(centers)
    a1 = np.array(
        [
            body_semi_axes(v, *targets.get(i, (1.0, 1.0)))[0]
            for v, i in zip(vols, ids, strict=True)
        ]
    )
    out: dict[int, dict] = {}
    for idx, aid in enumerate(ids):
        if selected_ids is not None and aid not in selected_ids:
            continue
        e, f = targets.get(aid, (1.0, 1.0))
        own = make_body(
            centers[idx],
            vols[idx],
            e,
            f,
            kappa,
            inflate,
            seed=aid,
            rot=(rot_by_id or {}).get(aid),
        )
        reach = own["semi"][0] + float(a1.max()) + float(film) + float(search_margin)
        nbrs = []
        for j in tree.query_ball_point(centers[idx], reach):
            if j == idx:
                continue
            ej, fj = targets.get(ids[j], (1.0, 1.0))
            nbrs.append(
                make_body(
                    centers[j],
                    vols[j],
                    ej,
                    fj,
                    1.0,
                    inflate,
                    seed=ids[j],
                    rot=(rot_by_id or {}).get(ids[j]),
                )
            )
        out[aid] = {"own": own, "neighbors": nbrs}
    return out
