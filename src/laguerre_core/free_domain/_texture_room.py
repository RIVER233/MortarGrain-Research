from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

__all__ = [
    "TextureRoomCurve",
    "calibrate_alpha",
    "default_curve",
    "physical_room_targets",
    "room_floor",
    "texture_room_beta",
]
DEFAULT_L_MIN = 2
DEFAULT_L_MAX = 24
DEFAULT_ALPHA = 0.8
DEFAULT_Q = 0.2
DEFAULT_SUBDIV = 3


@dataclass(frozen=True)
class TextureRoomCurve:
    a: np.ndarray
    psi: np.ndarray
    vol_ratio: np.ndarray
    beta_star: np.ndarray
    mtd_geo_over_r: np.ndarray
    mtd_over_r: np.ndarray
    inward_peak_over_r: np.ndarray
    subdiv: int
    l_min: int
    l_max: int
    alpha: float
    q: float
    n_rep: int
    seed: int

    def _a_from(self, column: np.ndarray, value: np.ndarray) -> np.ndarray:
        x = np.asarray(value, dtype=float)
        if column[0] > column[-1]:
            return np.interp(x, column[::-1], self.a[::-1])
        return np.interp(x, column, self.a)

    def a_from_psi(self, psi: np.ndarray) -> np.ndarray:
        return self._a_from(self.psi, psi)

    def a_from_mtd_over_r(self, mtd_over_r: np.ndarray) -> np.ndarray:
        return self._a_from(self.mtd_geo_over_r, mtd_over_r)

    def beta_of_a(self, a: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(a, float), self.a, self.beta_star)

    def psi_of_a(self, a: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(a, float), self.a, self.psi)

    def mtd_over_r_of_a(self, a: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(a, float), self.a, self.mtd_geo_over_r)

    def mtd_proxy_of_a(self, a: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(a, float), self.a, self.mtd_over_r)

    def to_json(self) -> dict:
        return {
            "note": "carve is scale invariant: a alone fixes psi, MTD/R and V(a)/V(0); beta* = V(1)/V(1-a*g) - 1",
            "spectrum": {
                "subdiv": self.subdiv,
                "l_min": self.l_min,
                "l_max": self.l_max,
                "alpha": self.alpha,
                "q": self.q,
            },
            "n_rep": self.n_rep,
            "seed": self.seed,
            "a": self.a.tolist(),
            "psi": self.psi.tolist(),
            "vol_ratio": self.vol_ratio.tolist(),
            "beta_star": self.beta_star.tolist(),
            "mtd_over_r": self.mtd_over_r.tolist(),
            "inward_peak_over_r": self.inward_peak_over_r.tolist(),
        }


def _build_curve(
    *,
    subdiv: int = DEFAULT_SUBDIV,
    l_min: int = DEFAULT_L_MIN,
    l_max: int = DEFAULT_L_MAX,
    alpha: float = DEFAULT_ALPHA,
    q: float = DEFAULT_Q,
    n_rep: int = 48,
    seed: int = 20260921,
    a_max: float = 0.6,
    da: float = 0.004,
) -> TextureRoomCurve:
    from scipy.spatial import ConvexHull
    from laguerre_core.free_domain._carve import CarveTexture

    tex = CarveTexture(
        int(subdiv), l_min=int(l_min), l_max=int(l_max), alpha=float(alpha)
    )
    m = len(tex.dirs)
    r0 = np.ones((m, 1))
    g = tex.groove_field(int(n_rep), np.random.default_rng(int(seed)), q=float(q))
    v0 = float(tex.vol_area(r0)[0][0])
    grid = np.round(np.arange(0.0, float(a_max) + 1e-09, float(da)), 6)
    psi = np.empty(len(grid))
    ratio = np.empty(len(grid))
    for k, a in enumerate(grid):
        v, ar = tex.vol_area(r0 * (1.0 - a * g))
        psi[k] = float(
            np.median((36.0 * np.pi * v * v) ** (1.0 / 3.0) / np.maximum(ar, 1e-30))
        )
        ratio[k] = float(np.median(v / v0))
    beta = 1.0 / np.maximum(ratio, 1e-30) - 1.0
    from laguerre_core.free_domain._carve import _sh_basis_lte

    basis = _sh_basis_lte(tex.dirs, 3)
    mtd = np.empty(len(grid))
    peak = np.empty(len(grid))
    for k, a in enumerate(grid):
        r = r0 * (1.0 - a * g)
        c, *_ = np.linalg.lstsq(basis, r, rcond=None)
        res = r - basis @ c
        rm = r.mean(axis=0)
        mtd[k] = float(np.median(np.sqrt((res**2).mean(axis=0)) / rm))
        peak[k] = float(np.median(np.maximum(-res, 0).mean(axis=0) / rm))
    mtd_geo = np.empty(len(grid))
    for k, a in enumerate(grid):
        r = r0 * (1.0 - a * g)
        pnt = r[:, :, None] * tex.dirs[:, None, :]
        vals = np.empty(r.shape[1])
        for j in range(r.shape[1]):
            q_ = pnt[:, j, :]
            tri = q_[tex.faces]
            cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            vol = abs(np.einsum("fi,fi->f", tri[:, 0], cr).sum() / 6.0)
            hull = ConvexHull(q_)
            vals[j] = (
                (hull.volume - vol)
                / hull.area
                / (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
            )
        mtd_geo[k] = float(np.median(vals))
    return TextureRoomCurve(
        a=grid,
        psi=psi,
        vol_ratio=ratio,
        beta_star=beta,
        mtd_geo_over_r=mtd_geo,
        mtd_over_r=mtd,
        inward_peak_over_r=peak,
        subdiv=int(subdiv),
        l_min=int(l_min),
        l_max=int(l_max),
        alpha=float(alpha),
        q=float(q),
        n_rep=int(n_rep),
        seed=int(seed),
    )


@lru_cache(maxsize=8)
def _cached(
    subdiv: int, l_min: int, l_max: int, alpha: float, q: float, n_rep: int, seed: int
) -> TextureRoomCurve:
    return _build_curve(
        subdiv=subdiv,
        l_min=l_min,
        l_max=l_max,
        alpha=alpha,
        q=q,
        n_rep=n_rep,
        seed=seed,
    )


def default_curve(
    *,
    subdiv: int = DEFAULT_SUBDIV,
    l_min: int = DEFAULT_L_MIN,
    l_max: int = DEFAULT_L_MAX,
    alpha: float = DEFAULT_ALPHA,
    q: float = DEFAULT_Q,
    n_rep: int = 48,
    seed: int = 20260921,
) -> TextureRoomCurve:
    return _cached(
        int(subdiv),
        int(l_min),
        int(l_max),
        float(alpha),
        float(q),
        int(n_rep),
        int(seed),
    )


def texture_room_beta(
    *,
    target: str = "mtd",
    mtd: np.ndarray | None = None,
    r_eq: np.ndarray | None = None,
    psi: np.ndarray | None = None,
    curve: TextureRoomCurve | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cv = curve if curve is not None else default_curve()
    key = str(target).lower()
    if key == "mtd":
        if mtd is None or r_eq is None:
            raise ValueError("target='mtd' needs both mtd and r_eq")
        a = cv.a_from_mtd_over_r(np.asarray(mtd, float) / np.asarray(r_eq, float))
    elif key == "psi":
        if psi is None:
            raise ValueError("target='psi' needs psi")
        a = cv.a_from_psi(np.asarray(psi, float))
    elif key in ("none", "off"):
        a = np.zeros(len(mtd if mtd is not None else psi), dtype=float)
    else:
        raise ValueError(f"unknown texture target {target!r} (mtd | psi | none)")
    return (cv.beta_of_a(a), a, cv.psi_of_a(a))


def room_floor(
    solid: np.ndarray,
    *,
    target: str = "mtd",
    mtd: np.ndarray | None = None,
    r_eq: np.ndarray | None = None,
    psi: np.ndarray | None = None,
    curve: TextureRoomCurve | None = None,
) -> dict:
    cv = curve if curve is not None else default_curve()
    beta, a, psi_pred = texture_room_beta(
        target=target, mtd=mtd, r_eq=r_eq, psi=psi, curve=cv
    )
    solid = np.asarray(solid, float)
    return {
        "floor": solid * (1.0 + beta),
        "beta": beta,
        "amplitude": a,
        "psi_predicted": psi_pred,
        "mtd_over_r_predicted": cv.mtd_over_r_of_a(a),
        "curve": cv,
    }


def calibrate_alpha(
    amplitude: np.ndarray,
    psi_target: np.ndarray,
    *,
    subdiv: int = DEFAULT_SUBDIV,
    l_min: int = DEFAULT_L_MIN,
    l_max: int = DEFAULT_L_MAX,
    q: float = DEFAULT_Q,
    lo: float = 0.2,
    hi: float = 3.0,
    iters: int = 22,
    n_sample: int = 2000,
    seed: int = 20260921,
    statistic: str = "median",
) -> dict:
    from laguerre_core.free_domain._carve import CarveTexture

    a_all = np.asarray(amplitude, float)
    psi_all = np.asarray(psi_target, float)
    n = len(a_all)
    if n == 0:
        raise ValueError("calibrate_alpha needs at least one particle")
    if n > int(n_sample):
        rng = np.random.default_rng(int(seed))
        k = np.sort(rng.choice(n, size=int(n_sample), replace=False))
        a, psi_t = (a_all[k], psi_all[k])
    else:
        a, psi_t = (a_all, psi_all)
    n = len(a)
    want = float(np.median(psi_t)) if statistic == "median" else float(psi_t.mean())

    def psi_at(alpha: float) -> np.ndarray:
        tex = CarveTexture(
            int(subdiv), l_min=int(l_min), l_max=int(l_max), alpha=float(alpha)
        )
        g = tex.groove_field(n, np.random.default_rng(int(seed)), q=float(q))
        r = np.ones((len(tex.dirs), 1)) * (1.0 - a[None, :] * g)
        v, ar = tex.vol_area(r)
        return (36.0 * np.pi * v * v) ** (1.0 / 3.0) / np.maximum(ar, 1e-30)

    lo_a, hi_a = (float(lo), float(hi))

    def mean_at(al: float) -> float:
        p = psi_at(al)
        return float(np.median(p)) if statistic == "median" else float(p.mean())

    got_lo, got_hi = (mean_at(lo_a), mean_at(hi_a))
    hist = [{"alpha": lo_a, "psi": got_lo}, {"alpha": hi_a, "psi": got_hi}]
    if not got_lo - 1e-09 <= want <= got_hi + 1e-09:
        return {
            "alpha": float("nan"),
            "converged": False,
            "wanted": want,
            "range": [got_lo, got_hi],
            "history": hist,
            "note": "the target sphericity is outside what this depth allows; the depth (Surface_MTD) and the sphericity are then mutually inconsistent at one scalar -- report, do not fudge",
        }
    for _ in range(int(iters)):
        mid = 0.5 * (lo_a + hi_a)
        got = mean_at(mid)
        hist.append({"alpha": mid, "psi": got})
        if got < want:
            lo_a = mid
        else:
            hi_a = mid
    alpha = 0.5 * (lo_a + hi_a)
    psi_p = psi_at(alpha)
    return {
        "alpha": float(alpha),
        "converged": True,
        "wanted": want,
        "statistic": statistic,
        "n_sample": int(n),
        "psi_predicted_p10": float(np.percentile(psi_p, 10)),
        "psi_predicted_p50": float(np.median(psi_p)),
        "psi_predicted_p90": float(np.percentile(psi_p, 90)),
        "psi_table_p10": float(np.percentile(psi_t, 10)),
        "psi_table_p50": float(np.median(psi_t)),
        "psi_table_p90": float(np.percentile(psi_t, 90)),
        "history": hist[-4:],
    }


def physical_room_targets(
    solid: np.ndarray,
    area: np.ndarray,
    domain_volume: float,
    *,
    floor: np.ndarray | None = None,
    beta: np.ndarray | None = None,
    eta_hat: np.ndarray | None = None,
    base: np.ndarray | None = None,
    centroid: np.ndarray | None = None,
    prune_ratio: float = 0.02,
    cap_ratio: float = 3.0,
    prune_mode: str = "target",
    knn: int = 8,
    closure_allow_overflow: bool = False,
) -> dict:
    solid = np.asarray(solid, float)
    area = np.asarray(area, float)
    if floor is None:
        if beta is None:
            raise ValueError("need floor or beta")
        floor = solid * (1.0 + np.asarray(beta, float))
    floor = np.asarray(floor, float)
    req = (
        floor
        if eta_hat is None
        else floor / np.clip(np.asarray(eta_hat, float), 1e-06, 1.0)
    )
    _overflow = bool(req.sum() > float(domain_volume) * (1.0 + 1e-09))
    if _overflow and closure_allow_overflow:
        pass
    elif _overflow:
        _eta_lo = (
            np.clip(np.asarray(eta_hat, float), 1e-06, 1.0)
            if eta_hat is not None
            else None
        )
        raise SystemExit(
            f"texture room does not fit: sum floor/eta {req.sum():.1f} > |Omega'| {float(domain_volume):.1f} mm^3.\n  components: Σfloor {float(floor.sum()):.2f} | Σfloor/η̂ {float(req.sum()):.2f} (uplift {float((req - floor).sum()):.2f}) | η̂ min/p50 {('n/a' if _eta_lo is None else f'{_eta_lo.min():.4f}/{np.median(_eta_lo):.4f}')} | Σarea {float(area.sum()):.1f} mm² | n_cells {len(floor)} | particles with floor>0 {int((floor > 0.0).sum())}; The texture target is asking for more room than the fine territory has -- shrink the target (--texture-target) or give the fine phase more territory; do NOT clamp silently."
        )
    a_sum = float(area.sum())
    if _overflow and closure_allow_overflow:
        _overflow_info = {
            "req_sum_mm3": float(req.sum()),
            "domain_mm3": float(domain_volume),
            "excess_mm3": float(req.sum() - float(domain_volume)),
        }
    else:
        _overflow_info = None
    if a_sum <= 0.0:
        raise SystemExit("physical_room_targets needs a positive total surface area")
    t = (float(domain_volume) - float(req.sum())) / a_sum
    tgt = req + area * t
    n_capped = 0
    starved = np.zeros(len(tgt), dtype=bool)
    if base is not None:
        b = np.asarray(base, float)
        if str(prune_mode) == "local":
            if centroid is None:
                raise ValueError(
                    "prune_mode='local' needs the cell centroids (kNN in space)"
                )
            from scipy.spatial import cKDTree

            cen = np.asarray(centroid, float)
            k = min(int(knn), max(len(b) - 1, 1))
            _d, idx = cKDTree(cen).query(cen, k=k + 1)
            nbr = np.median(b[np.atleast_2d(idx)[:, 1:]], axis=1)
            starved = b < float(prune_ratio) * nbr
        else:
            starved = b < float(prune_ratio) * np.maximum(tgt, floor)
        n_capped = int(starved.sum())
        if n_capped:
            tgt = np.where(starved, np.maximum(req, b * float(cap_ratio)), tgt)
    extra = tgt - req
    resid = float(domain_volume) - float(req.sum())
    if extra.sum() > 0.0:
        extra = extra * (resid / float(extra.sum()))
    elif resid > 0.0:
        extra = np.full(len(tgt), resid / len(tgt))
    tgt = req + extra
    n_capped_cap = 0
    cap_mask = np.ones(len(tgt), dtype=bool) if str(prune_mode) == "target" else starved
    if (
        base is not None
        and cap_ratio is not None
        and (float(cap_ratio) > 0.0)
        and cap_mask.any()
    ):
        b2 = np.asarray(base, float)
        lim = np.maximum(req, b2 * float(cap_ratio))
        for _i in range(8):
            over = (tgt > lim * (1.0 + 1e-12)) & cap_mask
            if _i == 0:
                n_capped_cap = int(over.sum())
            if not over.any():
                break
            freed = float((tgt - lim)[over].sum())
            tgt = np.where(over, lim, tgt)
            room = ~over & (tgt > req)
            if not room.any():
                break
            w = (tgt - req)[room]
            add = np.zeros_like(tgt)
            add[room] = w * (freed / float(w.sum()))
            tgt = tgt + add
        extra = tgt - req
    extra = tgt - req
    resid = float(domain_volume) - float(req.sum())
    if extra.sum() > 0.0:
        extra = extra * (resid / float(extra.sum()))
    elif resid > 0.0:
        extra = np.full(len(tgt), resid / len(tgt))
    tgt = req + extra
    t = float(extra.sum() / a_sum) if a_sum > 0.0 else 0.0
    return {
        "target": tgt,
        "floor": floor,
        "floor_req": req,
        "floor_sum_mm3": float(floor.sum()),
        "floor_req_sum_mm3": float(req.sum()),
        "req_above_floor_sum_mm3": float((req - floor).sum()),
        "extra_film_sum_mm3": float(extra.sum()),
        "extra_film_um": t,
        "extra_film_um_no_eta": float(
            (float(domain_volume) - float(floor.sum())) / a_sum
        )
        if a_sum > 0.0
        else 0.0,
        "domain_volume": float(domain_volume),
        "target_sum_mm3": float(tgt.sum()),
        "n_capped": n_capped,
        "n_capped_capacity": n_capped_cap,
        "prune_mode": str(prune_mode),
        "cap_ratio": None if cap_ratio is None else float(cap_ratio),
        "n_floor_kept": int((tgt >= req * (1.0 - 1e-12)).sum()),
        "closure_overflow": _overflow_info,
    }


ETA_HAT_THIN_EDGES: tuple[float, ...] = (
    0.2295,
    0.2907,
    0.3406,
    0.3857,
    0.4317,
    0.4795,
    0.5317,
    0.5921,
    0.6753,
)
ETA_HAT_THIN_VALUES: tuple[float, ...] = (
    0.8946,
    0.9398,
    0.9538,
    0.9618,
    0.9675,
    0.9716,
    0.9751,
    0.9779,
    0.9803,
    0.9829,
)
ETA_HAT_SOURCE: str = (
    "F50/psi full set, 80,680 particles; measured +44 % conservative margin"
)


def eta_hat_from_thin(thin: np.ndarray) -> np.ndarray:
    t = np.asarray(thin, float)
    b = np.clip(np.digitize(t, ETA_HAT_THIN_EDGES), 0, len(ETA_HAT_THIN_VALUES) - 1)
    return np.asarray(ETA_HAT_THIN_VALUES, float)[b]


def raise_to_requirement(
    tgt: np.ndarray, req: np.ndarray, domain_volume: float, *, tol: float = 1e-12
) -> tuple[np.ndarray, dict]:
    tgt = np.asarray(tgt, float)
    req = np.asarray(req, float)
    if tgt.shape != req.shape:
        raise ValueError(f"target shape {tgt.shape} != requirement shape {req.shape}")
    if req.sum() > float(domain_volume) * (1.0 + 1e-09):
        raise SystemExit(
            f"(T) requirement does not fit: Σfloor/η̂ {req.sum():.1f} > |Ω′| {float(domain_volume):.1f} mm³ -- shrink the texture target or give the fine end more territory; do not clamp silently."
        )
    raised = np.maximum(tgt, req)
    over = float(raised.sum() - float(domain_volume))
    surplus = np.maximum(raised - req, 0.0)
    pool = float(surplus.sum())
    if over > 0.0 and pool > 0.0:
        keep = max(0.0, 1.0 - over / pool)
        new = req + surplus * keep
        if new.sum() > float(domain_volume):
            new = req + surplus * (
                keep
                * (float(domain_volume) - req.sum())
                / max(float((surplus * keep).sum()), 1e-30)
            )
            new = np.minimum(new, np.maximum(req, new))
    else:
        new = raised if over <= 0.0 else req + surplus * 0.0
    info = {
        "n_raised": int((req > tgt * (1.0 + tol)).sum()),
        "raised_mm3": float((req - tgt)[req > tgt * (1.0 + tol)].sum()),
        "shaved_mm3": float(over if over > 0 else 0.0),
        "shave_fraction_of_surplus": float(
            min(max(over / pool, 0.0), 1.0) if pool > 0 else 0.0
        ),
        "n_changed": int((np.abs(new - tgt) > tol * np.maximum(tgt, 1e-30)).sum()),
        "max_raise_factor": float(np.max(req / np.maximum(tgt, 1e-30))),
        "target_sum_mm3": float(new.sum()),
        "domain_volume": float(domain_volume),
    }
    return (new, info)


def room_target_vector(
    *,
    solid: np.ndarray,
    fine: np.ndarray,
    floor_other: np.ndarray | None = None,
    domain_volume: float,
    texture_target: str = "psi",
    mtd: np.ndarray | None = None,
    psi: np.ndarray | None = None,
    subdiv: int = 3,
    l_min: int = 2,
    l_max: int = 24,
    alpha: float = 0.8,
    q: float = 0.2,
    thin_ratio: np.ndarray | None = None,
    coating: np.ndarray | None = None,
    coating_floor_mm: float | None = None,
    film_alloc_alpha: float = 0.0,
    film_alloc_form_gain: float = 0.0,
    film_form: tuple[np.ndarray, np.ndarray] | None = None,
    paste_slack: bool = False,
    base: np.ndarray | None = None,
    centroid: np.ndarray | None = None,
    prune_ratio: float = 0.02,
    cap_ratio: float = 3.0,
    prune_mode: str = "target",
    knn: int = 8,
    closure_allow_overflow: bool = False,
) -> dict:
    solid = np.asarray(solid, float)
    fine = np.asarray(fine, bool)
    if len(fine) != len(solid):
        raise ValueError(f"fine mask {len(fine)} != solid {len(solid)}")
    n_all = len(solid)

    def _sub(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        a = np.asarray(a, float)
        if len(a) == n_all:
            return a[fine]
        if len(a) == int(fine.sum()):
            return a
        raise ValueError(
            f"per-particle column has length {len(a)}; expected {n_all} (all cells) or {int(fine.sum())} (fine only)"
        )

    r_eq = (3.0 * solid / (4.0 * np.pi)) ** (1.0 / 3.0)
    cv = default_curve(
        subdiv=int(subdiv),
        l_min=int(l_min),
        l_max=int(l_max),
        alpha=float(alpha),
        q=float(q),
    )
    if psi is None:
        raise ValueError(
            "room_target_vector needs the per-particle sphericity (area = pi d^2/psi)"
        )
    rf = room_floor(
        solid[fine],
        target=str(texture_target),
        mtd=_sub(mtd),
        r_eq=r_eq[fine],
        psi=_sub(psi),
        curve=cv,
    )
    area_f = np.pi * (2.0 * r_eq[fine]) ** 2 / np.maximum(_sub(psi), 1e-06)
    eta = None
    if thin_ratio is not None:
        eta = np.ones(n_all)
        eta[fine] = eta_hat_from_thin(_sub(thin_ratio))
    coating_f = _sub(coating)
    n_coating_bound = 0
    tex_floor_f = np.asarray(rf["floor"], float).copy()
    film_lam = 1.0
    film_floor_um: float | None = None
    film_realloc_info: dict | None = None
    if coating_f is not None:
        coating_f = np.asarray(coating_f, float)
        if float(film_alloc_form_gain) > 0.0:
            if film_form is None:
                raise ValueError(
                    "film_alloc_form_gain > 0 needs `film_form = (elongation, flatness)` -- the per-particle design target form; refusing to guess (pass them, or leave gain = 0)"
                )
            from laguerre_core.free_domain._film_budget import (
                reallocate_film_budget_form,
            )

            _c0 = coating_f.copy()
            _ef = _sub(np.asarray(film_form[0], float))
            _ff = _sub(np.asarray(film_form[1], float))
            coating_f = reallocate_film_budget_form(
                area_f,
                2.0 * r_eq[fine],
                float(area_f @ _c0),
                elongation=_ef,
                flatness=_ff,
                gain=float(film_alloc_form_gain),
                t_min_mm=coating_floor_mm,
            )
            film_realloc_info = {
                "law": "form-gain (bounded wobble)",
                "form_gain": float(film_alloc_form_gain),
                "budget_mm3": float(area_f @ coating_f),
                "t_before_p50_um": 1000.0 * float(np.median(_c0)),
                "t_after_p50_um": 1000.0 * float(np.median(coating_f)),
                "t_after_min_um": 1000.0 * float(coating_f.min()),
                "t_after_max_um": 1000.0 * float(coating_f.max()),
            }
        elif float(film_alloc_alpha) > 0.0:
            from laguerre_core.free_domain._film_budget import reallocate_film_budget

            _c0 = coating_f.copy()
            coating_f = reallocate_film_budget(
                area_f,
                2.0 * r_eq[fine],
                float(area_f @ _c0),
                alpha=float(film_alloc_alpha),
                t_min_mm=coating_floor_mm,
            )
            film_realloc_info = {
                "law": "size power law (alpha special case)",
                "alpha": float(film_alloc_alpha),
                "budget_mm3": float(area_f @ coating_f),
                "t_before_p50_um": 1000.0 * float(np.median(_c0)),
                "t_after_p50_um": 1000.0 * float(np.median(coating_f)),
                "t_after_min_um": 1000.0 * float(coating_f.min()),
                "t_after_max_um": 1000.0 * float(coating_f.max()),
            }
        else:
            film_realloc_info = None
        _eta_f = (
            np.ones(int(fine.sum()))
            if eta is None
            else np.clip(np.asarray(eta, float), 1e-06, 1.0)[fine]
        )
        _paste_guard = 0.001 * float(domain_volume)

        def _req_at(t_vec: np.ndarray) -> float:
            fl = np.maximum(
                tex_floor_f, solid[fine] + area_f * np.asarray(t_vec, float)
            )
            return float((fl / _eta_f).sum())

        _budget = float(domain_volume) - _paste_guard
        if (
            bool(paste_slack)
            and floor_other is not None
            and (_req_at(coating_f) > _budget)
        ):
            if coating_floor_mm is None:
                raise SystemExit(
                    "the computed film coating does not fit in |Omega'| and no hard lower bound was given (`coating_floor_mm`) -- refusing to guess a reduction.  Pass the ITZ floor (e.g. 21.5 um) or free more territory."
                )
            t_lo = float(coating_floor_mm)
            if (coating_f < t_lo).any():
                raise SystemExit(
                    f"the requested film coating has values below the hard lower bound {1000.0 * t_lo:.1f} um -- the field itself violates the ITZ floor."
                )
            if _req_at(np.full_like(coating_f, t_lo)) > _budget:
                raise SystemExit(
                    f"even the hard ITZ floor {1000.0 * t_lo:.1f} um does not fit: sum(floor/eta) {_req_at(np.full_like(coating_f, t_lo)):.1f} > |Omega'| {float(domain_volume):.1f} mm^3 -- the packing is infeasible for this mix; no target vector can fix it (report: cannot solve)."
                )
            lo, hi = (0.0, 1.0)
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                if _req_at(t_lo + mid * (coating_f - t_lo)) <= _budget:
                    lo = mid
                else:
                    hi = mid
            film_lam = float(lo)
            coating_f = t_lo + film_lam * (coating_f - t_lo)
        need_f = solid[fine] + area_f * coating_f
        n_coating_bound = int((need_f > tex_floor_f).sum())
        rf["coating_mm"] = np.asarray(coating_f, float).copy()
        rf["coating_floor_mm3"] = need_f
        rf["texture_floor_mm3"] = tex_floor_f
        rf["floor"] = need_f
        film_floor_um = (
            None if coating_floor_mm is None else 1000.0 * float(coating_floor_mm)
        )
    floor_all = (
        np.asarray(floor_other, float).copy()
        if floor_other is not None
        else solid.copy()
    )
    floor_all[fine] = rf["floor"]
    area_all = np.zeros(n_all)
    area_all[fine] = area_f
    paste_slack_info: dict | None = None
    if bool(paste_slack) and floor_other is not None:
        _eta_all = (
            np.ones(n_all)
            if eta is None
            else np.clip(np.asarray(eta, float), 1e-06, 1.0)
        )
        req_fine = float((floor_all[fine] / _eta_all[fine]).sum())
        resid = float(domain_volume) - req_fine
        paste = ~fine
        cur = float(floor_all[paste].sum())
        if resid <= 0.0:
            raise SystemExit(
                f"particles alone do not fit: sum(floor/eta) over the fine phase {req_fine:.1f} > |Omega'| {float(domain_volume):.1f} mm^3.  Shrink the texture target or the coating, or give the fine phase more territory -- the paste cells have nothing left to give, so this is not a bookkeeping problem."
            )
        scale = 1.0 if cur <= 0.0 else min(1.0, resid / cur)
        if scale < 1.0:
            floor_all = floor_all.copy()
            floor_all[paste] *= scale
        paste_slack_info = {
            "req_fine_mm3": req_fine,
            "resid_for_paste_mm3": float(resid),
            "paste_floor_before_mm3": cur,
            "paste_floor_after_mm3": float(floor_all[paste].sum()),
            "scale": float(scale),
            "n_paste_cells": int(paste.sum()),
        }
    plan = physical_room_targets(
        solid,
        area_all,
        float(domain_volume),
        floor=floor_all,
        eta_hat=eta,
        base=base,
        centroid=centroid,
        prune_ratio=float(prune_ratio),
        cap_ratio=float(cap_ratio),
        prune_mode=str(prune_mode),
        knn=int(knn),
        closure_allow_overflow=bool(closure_allow_overflow),
    )
    if coating_f is not None:
        _req_all = np.asarray(plan["floor_req"], float)
        _tgt = np.asarray(plan["target"], float).copy()
        _extra = _tgt - _req_all
        _fine_extra = float(_extra[fine].sum())
        if _fine_extra > 1e-12:
            _tgt[fine] = _req_all[fine]
            _paste = ~fine
            if _paste.any() and float(_tgt[_paste].sum()) > 0.0:
                _tgt[_paste] = _tgt[_paste] + _fine_extra * (
                    _tgt[_paste] / float(_tgt[_paste].sum())
                )
            else:
                _w = np.maximum(np.asarray(floor_all, float)[fine], 1e-30)
                _tgt[fine] = _tgt[fine] + _fine_extra * (_w / float(_w.sum()))
            plan["target"] = _tgt
            plan["extra_film_sum_mm3"] = float((_tgt - _req_all).sum())
            _a_f = float(np.asarray(area_f, float).sum())
            plan["extra_film_um"] = (
                float((_tgt - _req_all).sum() / _a_f) if _a_f > 0.0 else 0.0
            )
            plan["target_sum_mm3"] = float(_tgt.sum())
            plan["single_film"] = {
                "moved_from_fine_to_paste_mm3": _fine_extra,
                "fine_extra_after_mm3": float((_tgt - _req_all)[fine].sum()),
            }
    plan["target"] = np.asarray(plan["target"], float)
    plan["film_lambda"] = float(film_lam)
    plan["film_floor_um"] = film_floor_um
    plan["film_alloc"] = film_realloc_info
    plan["film_t_p50_um"] = (
        None if coating_f is None else 1000.0 * float(np.median(coating_f))
    )
    plan["film_t_tail_um"] = (
        None if coating_f is None else 1000.0 * float(np.percentile(coating_f, 5))
    )
    plan["rf"] = rf
    plan["eta_hat"] = eta
    if paste_slack_info is not None:
        plan["paste_slack"] = paste_slack_info
    if coating_f is not None:
        _c = np.asarray(coating_f, float)
        plan["coating"] = {
            "basis": "per-particle film-field thickness (>= its own t_min)",
            "n_bound": int(n_coating_bound),
            "t_mm_p05": float(np.percentile(_c, 5)),
            "t_mm_p50": float(np.median(_c)),
            "t_mm_p95": float(np.percentile(_c, 95)),
            "demand_mm3": float((area_f * _c).sum()),
        }
    plan["spectrum"] = {
        "subdiv": cv.subdiv,
        "l_min": cv.l_min,
        "l_max": cv.l_max,
        "alpha": cv.alpha,
        "q": cv.q,
    }
    plan["fine_mask"] = fine
    plan["area"] = area_all
    return plan
