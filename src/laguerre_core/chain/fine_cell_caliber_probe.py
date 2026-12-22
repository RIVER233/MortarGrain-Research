import argparse
import json
import shutil
import sys
import time
import numpy as np


def ptp_form_batch(
    verts: np.ndarray, faces: np.ndarray, chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    V = np.asarray(verts, float)
    tri = np.asarray(faces, np.int64)
    n = len(V)
    E = np.ones(n)
    F = np.ones(n)
    if n == 0 or len(tri) < 1:
        return (E, F)
    eps = 1e-15
    for s in range(0, n, int(chunk)):
        e = min(n, s + int(chunk))
        v = V[s:e]
        if v.shape[1] < 3:
            continue
        p = v[:, tri]
        area = 0.5 * np.linalg.norm(
            np.cross(p[:, :, 1] - p[:, :, 0], p[:, :, 2] - p[:, :, 0]), axis=2
        )
        w = area.sum(axis=1)
        ssum = p.sum(axis=2)
        mom = (
            np.einsum("cf,cfvk,cfvl->ckl", area, p, p)
            + np.einsum("cf,cfk,cfl->ckl", area, ssum, ssum)
        ) / 12.0
        cen = (
            np.einsum("cf,cfk->ck", area, ssum)
            / (3.0 * np.where(w > eps, w, 1.0))[:, None]
        )
        cov = (
            mom / np.where(w > eps, w, 1.0)[:, None, None]
            - cen[:, :, None] * cen[:, None, :]
        )
        cov[w <= eps] = np.eye(3)
        axes = np.linalg.eigh(cov)[1][:, :, ::-1]
        proj = v @ axes
        d = np.sort(np.ptp(proj, axis=1), axis=1)[:, ::-1]
        ok = (d[:, 1] > eps) & (d[:, 2] > eps)
        E[s:e] = np.where(ok, d[:, 0] / np.maximum(d[:, 1], eps), 1.0)
        F[s:e] = np.where(ok, d[:, 1] / np.maximum(d[:, 2], eps), 1.0)
    return (E, F)
