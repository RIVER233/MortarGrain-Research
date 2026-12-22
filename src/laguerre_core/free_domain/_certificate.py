from __future__ import annotations
import itertools
import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "certify",
    "inscribed_requirements",
    "positive_cycle",
    "radius_for_volume",
    "required_kick",
]


def radius_for_volume(volume: np.ndarray) -> np.ndarray:
    v = np.asarray(volume, dtype=float)
    return np.cbrt(3.0 * np.maximum(v, 0.0) / (4.0 * np.pi))


def _sites(weights: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(weights, dtype=float).ravel()
    p = np.asarray(pts, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"pts must be (n, 3), got {p.shape}")
    if w.size != len(p):
        raise ValueError(f"{w.size} weights vs {len(p)} points")
    return (w, np.ascontiguousarray(p))


def _radii(radii: np.ndarray, n: int) -> np.ndarray:
    r = np.asarray(radii, dtype=float).ravel()
    if r.size == 1:
        r = np.full(n, float(r[0]))
    if r.size != n:
        raise ValueError(f"{r.size} radii vs {n} sites")
    if np.any(r < 0.0):
        raise ValueError("radii (inscribed-ball) must be non-negative")
    return r


def _cutoff(radii: np.ndarray, weights: np.ndarray, w_max: float) -> np.ndarray:
    return radii + np.sqrt(radii * radii + np.maximum(0.0, w_max - weights))


def _tree(pts: np.ndarray, tree: cKDTree | None) -> cKDTree:
    return cKDTree(pts) if tree is None else tree


def _knn(tree: cKDTree, pts: np.ndarray, k_near: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(pts)
    k = min(int(k_near) + 1, n)
    d, idx = tree.query(pts, k=k)
    if k == 1:
        d, idx = (d[:, None], idx[:, None])
    return (np.asarray(d, dtype=float), np.asarray(idx, dtype=np.int64))


def _overlap_pairs(d, idx, radii, rows):
    n = len(radii)
    valid = (idx < n) & (idx > rows[:, None])
    if not np.any(valid):
        empty = np.zeros((0, 2), dtype=np.int64)
        return (empty, 0.0)
    r_j = radii[np.minimum(idx, n - 1)]
    hit = valid & (d < radii[:, None] + r_j)
    pi = np.broadcast_to(rows[:, None], idx.shape)[hit]
    pj = idx[hit]
    pd = d[hit]
    worst = float(np.max(radii[pi] + radii[pj] - pd))
    return (np.stack([pi, pj], axis=1), worst)


def inscribed_requirements(
    weights: np.ndarray,
    pts: np.ndarray,
    radii: np.ndarray,
    *,
    film: float = 0.0,
    chunk: int = 4096,
) -> dict:
    w, p = _sites(weights, pts)
    n = len(w)
    r = _radii(radii, n) + float(film)
    if n == 0:
        z = np.zeros(0)
        return {
            "w_req": z,
            "j_bind": z.astype(np.int64),
            "d_bind": z,
            "w_max": 0.0,
            "cutoff": z,
            "n_terms": z.astype(np.int64),
        }
    w_max = float(w.max())
    cut = _cutoff(r, w, w_max)
    tree = cKDTree(p)
    step = max(int(chunk), 1)
    w_req = np.empty(n)
    j_bind = np.empty(n, dtype=np.int64)
    d_bind = np.empty(n)
    n_terms = np.empty(n, dtype=np.int64)
    for s in range(0, n, step):
        e = min(s + step, n)
        near = tree.query_ball_point(p[s:e], cut[s:e])
        counts = np.fromiter(map(len, near), dtype=np.int64, count=e - s)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        flat = np.fromiter(
            itertools.chain.from_iterable(near), dtype=np.int64, count=int(counts.sum())
        )
        i_of = np.repeat(np.arange(s, e), counts)
        diff = p[flat]
        diff -= p[i_of]
        d2 = np.einsum("ij,ij->i", diff, diff)
        r_i = np.repeat(r[s:e], counts)
        val = w[flat] + r_i * (2.0 * np.sqrt(d2)) - d2
        seg = np.maximum.reduceat(val, starts)
        w_req[s:e] = seg
        n_terms[s:e] = counts
        hit = np.flatnonzero(val == np.repeat(seg, counts))
        rows, first = np.unique(i_of[hit], return_index=True)
        j_bind[rows] = flat[hit[first]]
        d_bind[rows] = np.sqrt(d2[hit[first]])
    return {
        "w_req": w_req,
        "j_bind": j_bind,
        "d_bind": d_bind,
        "w_max": w_max,
        "cutoff": cut,
        "n_terms": n_terms,
    }


def required_kick(
    weights: np.ndarray,
    pts: np.ndarray,
    i: int,
    radius: float,
    *,
    exact: bool = True,
    tree: cKDTree | None = None,
    k_near: int = 32,
    film: float = 0.0,
) -> dict:
    w, p = _sites(weights, pts)
    n = len(w)
    idx = int(i)
    if not 0 <= idx < n:
        raise IndexError(f"site {idx} out of range for {n} sites")
    x_i = p[idx]
    w_i = float(w[idx])
    r_i = float(radius) + float(film)
    if r_i < 0.0:
        raise ValueError("radius must be non-negative")
    tree = _tree(p, tree)
    if exact:
        w_max = float(w.max())
        cut = r_i + float(np.sqrt(r_i * r_i + max(0.0, w_max - w_i)))
        nb = np.asarray(tree.query_ball_point(x_i, cut), dtype=np.int64)
        d = np.sqrt(np.einsum("ij,ij->i", p[nb] - x_i, p[nb] - x_i))
    else:
        k = min(int(k_near) + 1, n)
        d, nb = tree.query(x_i, k=k)
        d = np.atleast_1d(np.asarray(d, dtype=float))
        nb = np.atleast_1d(np.asarray(nb, dtype=np.int64))
    val = w[nb] + 2.0 * d * r_i - d * d
    best = int(np.argmax(val))
    w_req = float(val[best])
    return {
        "w_req": w_req,
        "dw": max(0.0, w_req - w_i),
        "j_bind": int(nb[best]),
        "d_bind": float(d[best]),
        "n_terms": int(len(nb)),
    }


def certify(
    weights: np.ndarray,
    pts: np.ndarray,
    radii: np.ndarray,
    *,
    k_near: int = 32,
    tree: cKDTree | None = None,
    exact: bool = False,
    chunk: int = 4096,
    film: float = 0.0,
) -> dict:
    w, p = _sites(weights, pts)
    n = len(w)
    r = _radii(radii, n) + float(film)
    if n == 0:
        z = np.zeros(0)
        return {
            "w_req": z,
            "deficit": z,
            "certified": np.zeros(0, dtype=bool),
            "n_certified": 0,
            "n_uncertified": 0,
            "w_max": 0.0,
            "exact": bool(exact),
            "pair_overlap_pairs": np.zeros((0, 2), dtype=np.int64),
            "pair_overlap_worst": 0.0,
            "j_bind": z.astype(np.int64),
            "d_bind": z,
            "n_terms": z.astype(np.int64),
            "cutoff": z,
        }
    w_max = float(w.max())
    cut = _cutoff(r, w, w_max)
    if exact:
        got = inscribed_requirements(w, p, r, chunk=chunk)
        pairs, worst = _exact_overlaps(p, r, chunk=chunk)
        j_bind, d_bind = (got["j_bind"], got["d_bind"])
        n_terms = got["n_terms"]
        w_req = got["w_req"]
    else:
        tree = _tree(p, tree)
        d, idx = _knn(tree, p, k_near)
        rows = np.arange(n)
        term = w[idx] + d * (2.0 * r[:, None]) - d * d
        best = np.argmax(term, axis=1)
        w_req = term[rows, best]
        j_bind = idx[rows, best]
        d_bind = d[rows, best]
        n_terms = np.full(n, d.shape[1], dtype=np.int64)
        pairs, worst = _overlap_pairs(d, idx, r, rows)
    deficit = w_req - w
    certified = deficit <= 0.0
    return {
        "w_req": w_req,
        "deficit": deficit,
        "certified": certified,
        "n_certified": int(np.count_nonzero(certified)),
        "n_uncertified": int(n - np.count_nonzero(certified)),
        "w_max": w_max,
        "exact": bool(exact),
        "pair_overlap_pairs": pairs,
        "pair_overlap_worst": float(worst),
        "j_bind": j_bind,
        "d_bind": d_bind,
        "n_terms": n_terms,
        "cutoff": cut,
    }


def _exact_overlaps(
    p: np.ndarray, r: np.ndarray, *, chunk: int
) -> tuple[np.ndarray, float]:
    n = len(r)
    if n < 2:
        return (np.zeros((0, 2), dtype=np.int64), 0.0)
    tree = cKDTree(p)
    rad = r + float(r.max())
    step = max(int(chunk), 1)
    found = []
    for s in range(0, n, step):
        e = min(s + step, n)
        near = tree.query_ball_point(p[s:e], rad[s:e])
        counts = np.fromiter(map(len, near), dtype=np.int64, count=e - s)
        if not counts.sum():
            continue
        flat = np.fromiter(
            itertools.chain.from_iterable(near), dtype=np.int64, count=int(counts.sum())
        )
        i_of = np.repeat(np.arange(s, e), counts)
        diff = p[flat]
        diff -= p[i_of]
        d = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        hit = (d < r[i_of] + r[flat]) & (i_of < flat)
        if np.any(hit):
            found.append(np.stack([i_of[hit], flat[hit]], axis=1))
    if not found:
        return (np.zeros((0, 2), dtype=np.int64), 0.0)
    pairs = np.unique(np.concatenate(found, axis=0), axis=0)
    d = np.linalg.norm(p[pairs[:, 1]] - p[pairs[:, 0]], axis=1)
    return (pairs, float(np.max(r[pairs[:, 0]] + r[pairs[:, 1]] - d)))


def positive_cycle(
    weights: np.ndarray,
    pts: np.ndarray,
    radii: np.ndarray,
    *,
    k_near: int = 32,
    max_iter: int = 200,
) -> dict:
    w, p = _sites(weights, pts)
    n = len(w)
    r = _radii(radii, n)
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    src, dst, b = _demand_graph(p, r, k_near)
    n_edges = len(src)
    out = {
        "found": False,
        "witness": None,
        "n_nodes": n,
        "n_edges": n_edges,
        "iterations": 0,
        "converged": False,
        "witness_b": 0.0,
    }
    if n == 0:
        return {**out, "converged": True}
    if n_edges == 0:
        return {**out, "converged": True}
    order = np.argsort(dst, kind="stable")
    src, dst, b = (src[order], dst[order], b[order])
    starts = np.searchsorted(dst, np.arange(n), side="left")
    counts = np.searchsorted(dst, np.arange(n), side="right") - starts
    safe = np.minimum(starts, n_edges - 1)
    has_edge = counts > 0
    dist = np.zeros(n)
    iterations = 0
    for _ in range(int(max_iter)):
        iterations += 1
        cand = dist[src] - b
        seg = np.minimum.reduceat(cand, safe)
        new = np.where(has_edge, np.minimum(dist, seg), dist)
        if np.array_equal(new, dist):
            return {**out, "iterations": iterations, "converged": True}
        dist = new
    cand = dist[src] - b
    seg = np.minimum.reduceat(cand, safe)
    hit = np.flatnonzero(has_edge[dst] & (cand == seg[dst]))
    if hit.size:
        first = np.unique(dst[hit], return_index=True)[1]
        pred = np.full(n, -1, dtype=np.int64)
        pred_b = np.zeros(n)
        pred[dst[hit[first]]] = src[hit[first]]
        pred_b[dst[hit[first]]] = b[hit[first]]
        for start in np.unique(
            np.concatenate([dst[hit], np.array([int(np.argmin(dist))])])
        )[:64]:
            node = int(start)
            path: list[int] = []
            seen: dict[int, int] = {}
            while node >= 0 and node not in seen and (len(path) <= n):
                seen[node] = len(path)
                path.append(node)
                node = int(pred[node])
            if node < 0 or node not in seen:
                continue
            cycle = path[seen[node] :] + [node]
            total = _cycle_b(cycle, src, dst, b)
            if total > 0.0:
                return {
                    **out,
                    "found": True,
                    "witness": cycle,
                    "iterations": iterations,
                    "converged": True,
                    "witness_b": total,
                }
    return {**out, "iterations": iterations}


def _demand_graph(
    p: np.ndarray, r: np.ndarray, k_near: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(r)
    if n < 2:
        z = np.zeros(0, dtype=np.int64)
        return (z, z, np.zeros(0))
    tree = cKDTree(p)
    d, idx = _knn(tree, p, k_near)
    i_of = np.repeat(np.arange(n), d.shape[1])
    j_of = idx.ravel()
    dd = d.ravel()
    ok = (j_of < n) & (j_of != i_of)
    i_of, j_of, dd = (i_of[ok], j_of[ok], dd[ok])
    b_ij = dd * (2.0 * r[i_of]) - dd * dd
    b_ji = dd * (2.0 * r[j_of]) - dd * dd
    src = np.concatenate([j_of[b_ij > 0.0], i_of[b_ji > 0.0]])
    dst = np.concatenate([i_of[b_ij > 0.0], j_of[b_ji > 0.0]])
    b = np.concatenate([b_ij[b_ij > 0.0], b_ji[b_ji > 0.0]])
    uniq = np.unique(
        src.astype(np.int64) * n + dst.astype(np.int64), return_index=True
    )[1]
    return (src[uniq], dst[uniq], b[uniq])


def _cycle_b(
    cycle: list[int], src: np.ndarray, dst: np.ndarray, b: np.ndarray
) -> float:
    lookup: dict[tuple[int, int], float] = {}
    for s, t, v in zip(src.tolist(), dst.tolist(), b.tolist(), strict=True):
        lookup[s, t] = v
    total = 0.0
    for a, c in itertools.pairwise(cycle):
        if (c, a) not in lookup:
            return 0.0
        total += lookup[c, a]
    return float(total)
