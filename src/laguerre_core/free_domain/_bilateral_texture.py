from __future__ import annotations
from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from laguerre_core.free_domain._affine_closure import close_within_wall_newton
from laguerre_core.free_domain._carve import _sh_basis_lte, fan_vol_area
from laguerre_core.free_domain._morphometry import convex_hull_deficit

__all__ = [
    "BilateralBasis",
    "BilateralTextureSpec",
    "bilateral_displace",
    "vertex_volume_weights",
]


@dataclass(frozen=True)
class BilateralTextureSpec:
    l_min: int = 4
    l_max: int = 10
    alpha: float = 1.0
    positive_cap: float = 0.08
    pit_exponent: float = 2.0
    bump_exponent: float = 0.5
    max_amplitude: float = 0.3
    samples: int = 16
    preserve_volume: bool = True
    closure_tol: float = 1e-12

    def validate(self) -> None:
        if not 0 <= int(self.l_min) <= int(self.l_max):
            raise ValueError(
                f"bilateral: need 0 <= l_min <= l_max, got {self.l_min}/{self.l_max}"
            )
        if not np.isfinite(self.alpha) or self.alpha < 0.0:
            raise ValueError("bilateral: alpha must be finite and non-negative")
        if not np.isfinite(self.positive_cap) or self.positive_cap < 0.0:
            raise ValueError("bilateral: positive_cap must be finite and non-negative")
        if not np.isfinite(self.max_amplitude) or self.max_amplitude <= 0.0:
            raise ValueError("bilateral: max_amplitude must be finite and positive")
        if int(self.samples) < 2:
            raise ValueError("bilateral: samples must be at least 2")
        if not np.isfinite(self.closure_tol) or self.closure_tol <= 0.0:
            raise ValueError("bilateral: closure_tol must be finite and positive")


@dataclass(frozen=True)
class BilateralBasis:
    dirs: np.ndarray
    faces: np.ndarray
    spec: BilateralTextureSpec
    basis: np.ndarray = field(repr=False)
    degrees: np.ndarray = field(repr=False)
    weights: np.ndarray = field(repr=False)

    @classmethod
    def build(
        cls, dirs: np.ndarray, faces: np.ndarray, spec: BilateralTextureSpec
    ) -> BilateralBasis:
        spec.validate()
        d = np.asarray(dirs, float)
        f = np.asarray(faces, np.int64)
        full = _sh_basis_lte(d, int(spec.l_max))
        ls = np.concatenate(
            [np.full(2 * ell + 1, ell) for ell in range(int(spec.l_max) + 1)]
        )
        keep = ls >= int(spec.l_min)
        if not keep.any():
            raise ValueError("bilateral: empty band-limit interval (l_min > l_max)")
        deg = ls[keep].astype(float)
        return cls(
            dirs=d,
            faces=f,
            spec=spec,
            basis=np.asarray(full[:, keep], float),
            degrees=deg,
            weights=deg ** (-float(spec.alpha)),
        )

    def raw_field(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        coeff = rng.normal(size=self.basis.shape[1]) * self.weights
        return np.asarray(self.basis @ coeff, float)


def vertex_volume_weights(
    dirs: np.ndarray, faces: np.ndarray, radii: np.ndarray
) -> np.ndarray:
    r = np.asarray(radii, float)
    f = np.asarray(faces, np.int64)
    tri = (r[:, None] * np.asarray(dirs, float))[f]
    v_tri = (
        np.abs(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0
    )
    w = np.zeros(r.shape[0], float)
    for c in range(3):
        np.add.at(w, f[:, c], v_tri)
    return w


@lru_cache(maxsize=8)
def _ring_neighbours_cached(n: int, key: bytes) -> tuple:
    from laguerre_core.free_domain._spikiness import ring_neighbours

    faces = np.frombuffer(key, np.int64).reshape(-1, 3)
    return tuple(ring_neighbours(faces, int(n)))


def _ring_neighbours(faces: np.ndarray, n: int) -> list[np.ndarray]:
    f = np.ascontiguousarray(np.asarray(faces, np.int64))
    return list(_ring_neighbours_cached(int(n), f.tobytes()))


def _one_sided_sharpen(
    h: np.ndarray, pit_exponent: float, bump_exponent: float
) -> tuple[np.ndarray, np.ndarray]:
    pos = np.maximum(h, 0.0)
    neg = np.maximum(-h, 0.0)
    mp, mn = (float(pos.max(initial=0.0)), float(neg.max(initial=0.0)))
    if mp <= 0.0 or mn <= 0.0:
        z = np.zeros_like(h)
        return (z, z)
    return ((pos / mp) ** float(bump_exponent), -((neg / mn) ** float(pit_exponent)))


def _face_area_on_wall(
    radii: np.ndarray, wall: np.ndarray, dirs: np.ndarray, faces: np.ndarray
) -> float:
    r = np.asarray(radii, float)
    tri = (r[:, None] * np.asarray(dirs, float))[np.asarray(faces, np.int64)]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
    )
    tot = float(area.sum())
    if tot <= 0.0:
        return 0.0
    touch = r >= np.asarray(wall, float) * (1.0 - 1e-09)
    return float((area * touch[np.asarray(faces, np.int64)].all(axis=1)).sum() / tot)


def bilateral_displace(
    shape: np.ndarray,
    wall: np.ndarray,
    volume: float,
    basis: BilateralBasis,
    *,
    seed: int,
    mtd_target: float | None = None,
    closure_mode: str = "isotropic",
) -> tuple[np.ndarray, dict]:
    spec = basis.spec
    s = np.asarray(shape, float)
    wl = np.asarray(wall, float)
    vol_t = float(volume)
    info: dict = {
        "status": "no_texture",
        "amplitude_positive": 0.0,
        "amplitude_negative": 0.0,
    }
    if vol_t <= 0.0 or s.size == 0 or float(s.max()) <= 0.0:
        return (s, info)
    h = basis.raw_field(int(seed))
    w = vertex_volume_weights(basis.dirs, basis.faces, s)
    if spec.preserve_volume:
        wsum = float(w.sum())
        if wsum > 0.0:
            h = h - float(np.sum(w * h) / wsum)
    pos, neg = _one_sided_sharpen(h, spec.pit_exponent, spec.bump_exponent)
    if not pos.any() or not neg.any():
        return (s, info)
    s_pos = float(np.sum(w * pos))
    s_neg = float(np.sum(w * neg))
    if spec.preserve_volume:
        if s_pos <= 0.0 or s_neg >= 0.0:
            return (s, info)
        ratio = s_pos / max(-s_neg, 1e-30)
    else:
        ratio = 1.0
    ladder = np.linspace(0.0, float(spec.positive_cap), max(int(spec.samples), 2))
    negative_ladder = np.minimum(
        ladder * ratio if spec.preserve_volume else ladder, float(spec.max_amplitude)
    )
    trial = s[:, None] * (
        1.0 + pos[:, None] * ladder[None, :] + neg[:, None] * negative_ladder[None, :]
    )
    if not np.all(np.isfinite(trial)) or float(np.min(trial)) <= 0.0:
        return (s, {**info, "status": "infeasible"})
    mode = str(closure_mode).strip().lower()
    if mode not in ("bounded", "isotropic"):
        raise ValueError(
            f"bilateral_displace: closure_mode must be 'bounded' or 'isotropic', got {closure_mode!r}"
        )
    close_iterations = 0
    if mode == "bounded":
        candidates, close_info = close_within_wall_newton(
            trial, wl, vol_t, basis.dirs, basis.faces, tol=float(spec.closure_tol)
        )
        ok = np.asarray(close_info.get("ok", np.zeros(len(ladder), dtype=bool)), bool)
        if candidates is None or not ok.any():
            return (
                s,
                {
                    **info,
                    "status": "infeasible",
                    "texture_closure_mode": "bounded_newton",
                },
            )
        feasible = [
            (
                np.asarray(candidates[:, j], float),
                float(ladder[j]),
                float(negative_ladder[j]),
            )
            for j in np.flatnonzero(ok)
        ]
        close_iterations = int(close_info.get("iterations", 0))
    else:
        feasible = []
        for j, d_pos in enumerate(ladder):
            r = np.minimum(trial[:, j], wl)
            vol, _a = fan_vol_area(basis.dirs, basis.faces, r[:, None])
            v = float(vol[0])
            if not np.isfinite(v) or v <= 0.0:
                continue
            r = r * (vol_t / v) ** (1.0 / 3.0)
            if np.any(r > wl * (1.0 + 1e-09)):
                continue
            feasible.append((r, float(d_pos), float(negative_ladder[j])))
    if not feasible:
        return (s, {**info, "status": "infeasible", "texture_closure_mode": mode})
    if (
        mtd_target is not None
        and np.isfinite(float(mtd_target))
        and (float(mtd_target) > 0.0)
    ):
        scored = [
            (
                abs(
                    convex_hull_deficit(r, basis.dirs, basis.faces) - float(mtd_target)
                ),
                idx,
            )
            for idx, (r, _dp, _dn) in enumerate(feasible)
        ]
        pick = min(scored, key=lambda it: (it[0], it[1]))[1]
    else:
        pick = len(feasible) - 1
    r, d_pos, d_neg = feasible[pick]
    v = float(fan_vol_area(basis.dirs, basis.faces, r[:, None])[0][0])
    return (
        r,
        {
            "status": "ok",
            "amplitude_positive": float(d_pos),
            "amplitude_negative": float(d_neg),
            "depth_ratio": float(ratio),
            "volume_rel_error": v / vol_t - 1.0,
            "mtd_over_r": convex_hull_deficit(r, basis.dirs, basis.faces),
            "wall_contact_area_frac": _face_area_on_wall(
                r, wl, basis.dirs, basis.faces
            ),
            "texture_closure_mode": "bounded_newton"
            if mode == "bounded"
            else "isotropic",
            "texture_closure_iterations": int(close_iterations),
        },
    )
