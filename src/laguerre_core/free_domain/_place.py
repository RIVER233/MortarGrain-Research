from __future__ import annotations
import time
import numpy as np
from scipy.spatial import cKDTree
from laguerre_core.free_domain._obstacles import ObstacleSet

__all__ = ["body_violations", "place_fines_in_free_domain"]


def body_violations(
    points: np.ndarray, radii: np.ndarray, obstacles: ObstacleSet, film: float
) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    rad = np.asarray(radii, dtype=float)
    bad = np.zeros(len(pts), dtype=bool)
    if len(pts) == 0 or obstacles.n == 0:
        return bad
    hint = float(rad.max() + float(film))
    pts2 = np.einsum("ij,ij->i", pts, pts)
    for j in range(obstacles.n):
        c = obstacles.center[j]
        d2 = pts2 - 2.0 * (pts @ c) + float(c @ c)
        lim = float(obstacles.reach_radius[j]) + rad + film
        idx = np.flatnonzero(d2 <= lim * lim)
        if not len(idx):
            continue
        d = obstacles.distances(pts[idx], j, at_least=hint)
        bad[idx[d < rad[idx] + film]] = True
    return bad


def _overlap_mask(
    cand: np.ndarray,
    crad: np.ndarray,
    sources: list[tuple[np.ndarray, np.ndarray, cKDTree]],
    overlap_ratio: float,
) -> np.ndarray:
    bad = np.zeros(len(cand), dtype=bool)
    if not len(cand) or not sources:
        return bad
    hits = []
    for pts_s, rad_s, tree in sources:
        if len(pts_s) == 0:
            hits.append(None)
            continue
        hits.append(
            tree.query_ball_point(
                cand, crad + float(rad_s.max()), workers=-1, return_sorted=False
            )
        )
    for k in range(len(cand)):
        for si, (pts_s, rad_s, _tree) in enumerate(sources):
            h = hits[si]
            if h is None or len(h[k]) == 0:
                continue
            hh = np.asarray(h[k], dtype=np.int64)
            if np.any(
                np.linalg.norm(pts_s[hh] - cand[k], axis=1)
                < overlap_ratio * (crad[k] + rad_s[hh])
            ):
                bad[k] = True
                break
    return bad


def _greedy_pick(
    cand: np.ndarray,
    crad: np.ndarray,
    keep: np.ndarray,
    cand_slot: np.ndarray,
    overlap_ratio: float,
) -> np.ndarray:
    idx = np.flatnonzero(keep)
    if len(idx) < 2:
        return idx
    order = idx[np.argsort(-crad[idx], kind="stable")]
    p, r, slot = (cand[order], crad[order], cand_slot[order])
    pairs = cKDTree(p).query_pairs(
        float(2.0 * overlap_ratio * float(r.max())), output_type="ndarray"
    )
    if len(pairs):
        d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
        pairs = pairs[d < overlap_ratio * (r[pairs[:, 0]] + r[pairs[:, 1]])]
    m = len(order)
    deg = (
        np.bincount(pairs.ravel(), minlength=m)
        if len(pairs)
        else np.zeros(m, dtype=np.int64)
    )
    start = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(deg, out=start[1:])
    if len(pairs):
        src = np.concatenate((pairs[:, 0], pairs[:, 1]))
        dst = np.concatenate((pairs[:, 1], pairs[:, 0]))
        nbr = dst[np.argsort(src, kind="stable")]
    else:
        nbr = np.empty(0, dtype=np.int64)
    start_l, nbr_l, slot_l = (start.tolist(), nbr.tolist(), slot.tolist())
    taken = np.zeros(m, dtype=bool)
    slot_done = np.zeros(int(slot.max()) + 1, dtype=bool)
    for j in range(m):
        s = slot_l[j]
        if slot_done[s]:
            continue
        for t in range(start_l[j], start_l[j + 1]):
            if taken[nbr_l[t]]:
                break
        else:
            taken[j] = True
            slot_done[s] = True
    return order[taken]


def place_fines_in_free_domain(
    points: np.ndarray,
    radii: np.ndarray,
    obstacles: ObstacleSet,
    box: float,
    film: float,
    seed: int = 2026,
    *,
    fixed: np.ndarray | None = None,
    batch: int = 512,
    tries: int = 24,
    max_batches: int = 400,
    overlap_ratio: float = 1.0,
    overlap_radii: np.ndarray | None = None,
    local_sigma: float = 0.0,
    sigma_growth: float = 0.15,
    tail_accept: float = 0.02,
    tail_patience: int = 6,
    target_block: int | None = None,
    max_rounds: int = 24,
    verbose: bool = True,
) -> dict:
    pts = np.asarray(points, dtype=float).copy()
    rad = np.asarray(radii, dtype=float)
    rad_ov = rad if overlap_radii is None else np.asarray(overlap_radii, dtype=float)
    if rad_ov.shape != rad.shape:
        raise ValueError(
            f"overlap_radii must match radii shape ({rad_ov.shape} vs {rad.shape})"
        )
    if np.any(rad_ov < 0.0):
        raise ValueError("overlap_radii must be non-negative")
    if not np.all(np.isfinite(rad_ov)):
        raise ValueError("overlap_radii must be finite")
    n = len(pts)
    fixed_mask = (
        np.zeros(n, dtype=bool)
        if fixed is None
        else np.asarray(fixed, dtype=bool).copy()
    )
    if fixed_mask.any():
        viol = body_violations(pts[fixed_mask], rad[fixed_mask], obstacles, film)
        if viol.any():
            raise ValueError(f"{int(viol.sum())} fixed particles violate the body film")
    todo = np.flatnonzero(~fixed_mask)
    todo = todo[np.argsort(-rad[todo])]
    rng = np.random.default_rng(seed)
    placed = fixed_mask.copy()
    t0 = time.time()
    n_batch = 0
    tail_streak = 0
    stopped_early = False
    n_cand = 0
    timing = {"film": 0.0, "overlap": 0.0, "index": 0.0, "accept": 0.0}
    acc_pts = np.empty((batch, 3), dtype=float)
    acc_rad = np.empty(batch, dtype=float)
    while len(todo) and n_batch < int(max_batches):
        n_batch += 1
        chunk = todo[:batch]
        n_slot = len(chunk)
        block = int(n_slot if target_block is None else min(target_block, n_slot))
        live = np.arange(n_slot, dtype=np.int64)
        n_acc = 0
        spent = 0
        n_round = 0
        t1 = time.perf_counter()
        placed_pts, placed_rad = (pts[placed], rad_ov[placed])
        sources: list[tuple[np.ndarray, np.ndarray, cKDTree]] = []
        if len(placed_pts) and overlap_ratio > 0.0:
            sources.append((placed_pts, placed_rad, cKDTree(placed_pts)))
        timing["index"] += time.perf_counter() - t1
        while len(live) and n_round < int(max_rounds) and (spent < int(tries)):
            k = max(1, min(int(tries) - spent, block // len(live)))
            slots = chunk[live]
            spent += k
            n_round += 1
            if local_sigma > 0.0:
                sig = local_sigma * (1.0 + sigma_growth * (n_batch + n_round))
                base = np.repeat(pts[slots], k, axis=0)
                cand = base + rng.normal(scale=sig, size=base.shape)
                np.clip(cand, 0.0, box, out=cand)
            else:
                cand = rng.random((len(live) * k, 3)) * box
            crad = np.repeat(rad[slots], k)
            crad_ov = np.repeat(rad_ov[slots], k)
            cand_slot = np.repeat(np.arange(len(live), dtype=np.int64), k)
            n_cand += len(cand)
            t1 = time.perf_counter()
            ok = ~body_violations(cand, crad, obstacles, film)
            timing["film"] += time.perf_counter() - t1
            if ok.any() and overlap_ratio > 0.0:
                t1 = time.perf_counter()
                here = list(sources)
                if n_acc:
                    here.append(
                        (acc_pts[:n_acc], acc_rad[:n_acc], cKDTree(acc_pts[:n_acc]))
                    )
                if here:
                    ok &= ~_overlap_mask(cand, crad_ov, here, overlap_ratio)
                timing["overlap"] += time.perf_counter() - t1
            t1 = time.perf_counter()
            keep = _greedy_pick(cand, crad_ov, ok, cand_slot, overlap_ratio)
            if len(keep):
                uniq, first = np.unique(cand_slot[keep], return_index=True)
                sel = keep[first]
                dst = chunk[live[uniq]]
                pts[dst] = cand[sel]
                placed[dst] = True
                acc_pts[n_acc : n_acc + len(uniq)] = cand[sel]
                acc_rad[n_acc : n_acc + len(uniq)] = crad_ov[sel]
                n_acc += len(uniq)
                mark = np.zeros(len(live), dtype=bool)
                mark[uniq] = True
                live = live[~mark]
            timing["accept"] += time.perf_counter() - t1
        todo = todo[~placed[todo]]
        if int(tail_patience) > 0 and n_slot:
            if n_acc < float(tail_accept) * n_slot:
                tail_streak += 1
            else:
                tail_streak = 0
            if tail_streak >= int(tail_patience):
                stopped_early = True
                if verbose:
                    print(
                        f"    [rsa] tail: {n_acc}/{n_slot} placed for {tail_streak} batches -> leaving {len(todo)} slot(s) to the caller's fallback ({time.time() - t0:.0f}s)",
                        flush=True,
                    )
                break
        if verbose and (n_batch % 5 == 0 or not n_acc):
            print(
                f"    [rsa] batch {n_batch:4d}  placed {int(placed.sum()):6d}/{n}  pending {len(todo):6d}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if not n_acc:
            break
    return {
        "points": pts,
        "placed": placed,
        "pending": todo,
        "n_pending": int((~placed).sum()),
        "wall_s": time.time() - t0,
        "n_batch": n_batch,
        "stopped_early": bool(stopped_early),
        "n_cand": int(n_cand),
        "timing": timing,
    }
