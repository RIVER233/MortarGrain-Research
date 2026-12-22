from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import sph_harm_y

__all__ = ["CarveTexture", "fan_vol_area", "icosphere", "texture_depth"]


def fan_vol_area(
    dirs: np.ndarray, faces: np.ndarray, radii: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(radii)[:, :, None] * np.asarray(dirs)[:, None, :]
    f0, f1, f2 = (faces[:, 0], faces[:, 1], faces[:, 2])
    v0, v1, v2 = (pts[f0], pts[f1], pts[f2])
    cr = np.cross(v1 - v0, v2 - v0)
    vol = np.abs(np.einsum("fnc,fnc->n", v0, cr)) / 6.0
    area = 0.5 * np.sqrt(np.einsum("fnc,fnc->fn", cr, cr)).sum(axis=0)
    return (vol, area)


def icosphere(subdiv: int = 2) -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + np.sqrt(5.0)) / 2.0
    v = np.array(
        [
            [-1, t, 0],
            [1, t, 0],
            [-1, -t, 0],
            [1, -t, 0],
            [0, -1, t],
            [0, 1, t],
            [0, -1, -t],
            [0, 1, -t],
            [t, 0, -1],
            [t, 0, 1],
            [-t, 0, -1],
            [-t, 0, 1],
        ],
        dtype=float,
    )
    f = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int64,
    )
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(int(subdiv)):
        cache: dict[tuple[int, int], int] = {}
        vs = v.tolist()
        new_faces = []
        for tri in f.tolist():
            mids = []
            for x, y in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (x, y) if x < y else (y, x)
                k = cache.get(key)
                if k is None:
                    vs.append([(vs[x][i] + vs[y][i]) / 2.0 for i in range(3)])
                    k = len(vs) - 1
                    cache[key] = k
                mids.append(k)
            m01, m12, m20 = mids
            new_faces += [
                [tri[0], m01, m20],
                [tri[1], m12, m01],
                [tri[2], m20, m12],
                [m01, m12, m20],
            ]
        v = np.asarray(vs, dtype=float)
        f = np.asarray(new_faces, dtype=np.int64)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
    return (v, f)


@dataclass
class CarveResult:
    radii: np.ndarray
    amplitude: np.ndarray
    amplitude_max: np.ndarray
    scale: np.ndarray
    sphericity: np.ndarray
    volume: np.ndarray
    volume_error: np.ndarray
    fill: np.ndarray
    inside: np.ndarray
    reached: np.ndarray
    volume_limited: np.ndarray
    groove: np.ndarray
    n_zero_base_dirs: np.ndarray | None = None
    mtd_over_r: np.ndarray | None = None
    spectral_alpha: np.ndarray | None = None
    body_rotation: np.ndarray | None = None
    generation_template: int = -1
    generation_seed: int = -1


def _sh_basis_lte(dirs: np.ndarray, l_max: int) -> np.ndarray:
    d = np.asarray(dirs, float)
    ang = np.arccos(np.clip(d[:, 2], -1.0, 1.0))
    azi = np.arctan2(d[:, 1], d[:, 0])
    cols = []
    for ell in range(int(l_max) + 1):
        for m in range(-ell, ell + 1):
            y = sph_harm_y(ell, m, ang, azi)
            cols.append(np.sqrt(2.0) * (y.real if m > 0 else y.imag) if m else y.real)
    return np.stack(cols, axis=1)


def texture_depth(
    radii: np.ndarray, dirs: np.ndarray, l_max: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(dirs, float)
    r = np.asarray(radii, float)
    m = len(d)
    if r.ndim == 1:
        r = r[:, None]
    elif r.shape[0] != m and r.shape[1] == m:
        r = r.T
    elif r.shape[0] != m:
        raise ValueError(f"radii {r.shape} does not match the {m} directions in dirs")
    basis = _sh_basis_lte(d, int(l_max))
    coef, *_ = np.linalg.lstsq(basis, r, rcond=None)
    resid = r - basis @ coef
    r_mean = np.maximum(r.mean(axis=0), 1e-30)
    mtd = np.sqrt((resid**2).mean(axis=0)) / r_mean
    peak = np.maximum(-resid, 0.0).mean(axis=0) / r_mean
    return (mtd, peak)


class CarveTexture:
    def __init__(
        self,
        subdiv: int = 3,
        *,
        l_min: int = 2,
        l_max: int = 24,
        alpha: float = 0.8,
        dtype=np.float32,
    ) -> None:
        self.dirs, self.faces = icosphere(int(subdiv))
        ang = np.arccos(np.clip(self.dirs[:, 2], -1.0, 1.0))
        azi = np.arctan2(self.dirs[:, 1], self.dirs[:, 0])
        cols = []
        for ell in range(int(l_min), int(l_max) + 1):
            for m in range(-ell, ell + 1):
                y = sph_harm_y(ell, m, ang, azi)
                cols.append(
                    np.sqrt(2.0) * (y.real if m > 0 else y.imag) if m else y.real
                )
        self.basis = np.stack(cols, axis=1).astype(dtype)
        ls = np.concatenate(
            [np.full(2 * ell + 1, ell) for ell in range(int(l_min), int(l_max) + 1)]
        )
        self.weights = ls.astype(dtype) ** (-float(alpha))
        self.degrees = ls
        self.alpha = float(alpha)
        self.dtype = dtype
        self.subdiv = int(subdiv)

    def vol_area(self, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return fan_vol_area(self.dirs, self.faces, radii)

    def sphericity(self, radii: np.ndarray) -> np.ndarray:
        vol, area = self.vol_area(radii)
        return (36.0 * np.pi * vol * vol) ** (1.0 / 3.0) / np.maximum(area, 1e-30)

    def target_rel_extents(self, radii: np.ndarray) -> np.ndarray:
        from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

        r = np.asarray(radii, dtype=np.float64)
        if r.ndim == 1:
            r = r[:, None]
        out = np.empty((r.shape[1], 3))
        for j in range(r.shape[1]):
            e, f = compute_target_form_ratios(r[:, j, None] * self.dirs, self.faces)
            out[j] = (1.0, 1.0 / max(e, 1e-09), 1.0 / max(e * f, 1e-09))
        return out

    def groove_field(
        self, n: int, rng: np.random.Generator, *, q: float = 0.2
    ) -> np.ndarray:
        c = rng.normal(size=(self.basis.shape[1], int(n))).astype(self.dtype)
        d = self.basis @ (c * self.weights[:, None])
        g = np.maximum(-d, 0.0)
        g /= np.maximum(g.max(axis=0), 1e-30)
        return (g ** float(q)).astype(self.dtype)

    def carve(
        self,
        r0: np.ndarray,
        envelope_ratio: float,
        target_sphericity: np.ndarray | float,
        target_volume: np.ndarray,
        *,
        seed: int = 0,
        iters: int = 12,
        q: float = 0.2,
        rng: np.random.Generator | None = None,
        groove: np.ndarray | None = None,
        amplitude: np.ndarray | None = None,
    ) -> CarveResult:
        r0 = np.asarray(r0, dtype=self.dtype)
        if r0.ndim == 1:
            r0 = np.broadcast_to(r0[None, :], (len(self.dirs), len(r0))).copy()
        n = r0.shape[1]
        tgt_psi = np.broadcast_to(np.asarray(target_sphericity, dtype=np.float64), (n,))
        tgt_vol = np.asarray(target_volume, dtype=np.float64)
        rng = rng or np.random.default_rng(int(seed))
        g = self.groove_field(n, rng, q=q) if groove is None else groove
        base = r0 * float(envelope_ratio)

        def vol_psi(a):
            v, ar = self.vol_area(base * (1.0 - a[None, :] * g))
            return (v, (36.0 * np.pi * v * v) ** (1.0 / 3.0) / np.maximum(ar, 1e-30))

        av = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        samp = np.stack([vol_psi(np.full(n, av[k]))[0] for k in range(4)])
        coeff = np.linalg.inv(np.vander(av, 4, increasing=True)) @ samp

        def poly(a):
            return ((coeff[3] * a + coeff[2]) * a + coeff[1]) * a + coeff[0]

        lo, hi = (np.zeros(n), np.ones(n))
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            above = poly(mid) > tgt_vol
            lo, hi = (np.where(above, mid, lo), np.where(above, hi, mid))
        a_max = 0.5 * (lo + hi)
        if amplitude is None:
            lo, hi = (np.zeros(n), a_max)
            for _ in range(int(iters)):
                a = 0.5 * (lo + hi)
                _, psi = vol_psi(a)
                hi, lo = (
                    np.where(psi > tgt_psi, hi, a),
                    np.where(psi > tgt_psi, a, lo),
                )
            a = 0.5 * (lo + hi)
        else:
            a = np.minimum(
                np.broadcast_to(np.asarray(amplitude, dtype=self.dtype), (n,)), a_max
            )
        v_a, psi = vol_psi(a)
        s_want = (tgt_vol / np.maximum(v_a, 1e-30)) ** (1.0 / 3.0)
        s = np.minimum(s_want, 1.0)
        volume_limited = s_want > 1.0 + 1e-09
        radii = base * (1.0 - a[None, :] * g) * s[None, :]
        vol, _ = self.vol_area(radii)
        _nz = base <= 1e-30
        n_zero = _nz.sum(axis=0) if _nz.any() else np.zeros(n, dtype=np.int64)
        fill = np.divide(
            radii, base, out=np.zeros_like(radii, dtype=np.float64), where=~_nz
        ).max(axis=0)
        inside = fill <= 1.0 + 1e-09
        reached = np.abs(psi - tgt_psi) <= 0.001
        return CarveResult(
            radii=radii,
            amplitude=a,
            amplitude_max=a_max,
            scale=s,
            sphericity=psi,
            volume=vol,
            volume_error=vol / tgt_vol - 1.0,
            fill=fill,
            inside=inside,
            reached=reached,
            groove=g,
            volume_limited=volume_limited,
            n_zero_base_dirs=np.asarray(n_zero, dtype=np.int64),
        )
