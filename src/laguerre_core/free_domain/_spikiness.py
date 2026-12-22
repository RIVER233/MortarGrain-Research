from __future__ import annotations
import numpy as np


def ring_neighbours(faces: np.ndarray, n: int) -> list[np.ndarray]:
    adj: list[set[int]] = [set() for _ in range(int(n))]
    for a, b, c in np.asarray(faces, np.int64):
        adj[a].update((b, c))
        adj[b].update((a, c))
        adj[c].update((a, b))
    return [np.fromiter(sorted(s), np.int64) for s in adj]


def radial_spikiness(
    radii: np.ndarray, faces: np.ndarray, nbrs: list[np.ndarray] | None = None
) -> np.ndarray:
    r = np.asarray(radii, float)
    if r.ndim == 1:
        r = r[None, :]
    m = r.shape[1]
    if nbrs is None:
        nbrs = ring_neighbours(faces, m)
    rn = r / np.maximum(r.mean(axis=1, keepdims=True), 1e-30)
    lap = np.empty_like(rn)
    for i, nb in enumerate(nbrs):
        lap[:, i] = rn[:, i] - rn[:, nb].mean(axis=1)
    return np.median(np.abs(lap), axis=1)
