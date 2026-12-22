from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from laguerre_core.free_domain._hull_bank import mesh_planes, offset_polytope
from laguerre_core.packing.solver_core.paste_film import (
    compute_coating_segmented,
    resolve_t_min_um,
)

__all__ = [
    "FilmField",
    "ShellCertificate",
    "allocate_facet_film",
    "build_film_obstacles",
    "build_film_obstacles_facet",
    "film_field",
    "hull_surface_area_mm2",
    "shell_volume_minkowski_mm3",
    "shell_volume_reserved_mm3",
    "homothetic_clearance_mm",
    "pair_shell_margin_mm",
    "packing_at_wc",
    "certify_shells",
]
_PSI_CLIP = (0.3, 1.0)


@dataclass(frozen=True)
class FilmField:
    wc: float
    mode: str
    packing: float
    phi_star: float
    domain_volume_mm3: float
    t_min_mm: float
    alpha: float
    t_max_mm: float
    d_start_mm: float
    thickness_mm: np.ndarray
    diameters_mm: np.ndarray
    sphericity: np.ndarray
    bare_volume_mm3: np.ndarray
    v_excess_mm3: float
    capped: bool
    alloc: str = "flat"
    alloc_n: float = 2.0
    alloc_beta: float = float("nan")
    alloc_t_max_mm: float = float("nan")

    @property
    def surface_area_mm2(self) -> np.ndarray:
        psi = np.clip(np.asarray(self.sphericity, dtype=float), *_PSI_CLIP)
        return np.pi * np.asarray(self.diameters_mm, dtype=float) ** 2 / psi

    @property
    def sphere_area_mm2(self) -> np.ndarray:
        return np.pi * np.asarray(self.diameters_mm, dtype=float) ** 2

    @property
    def ept_demand_mm3(self) -> np.ndarray:
        return self.surface_area_mm2 * np.asarray(self.thickness_mm, dtype=float)

    @property
    def mainline_shell_mm3(self) -> np.ndarray:
        return self.ept_demand_mm3

    @property
    def sphere_shell_mm3(self) -> np.ndarray:
        d = np.asarray(self.diameters_mm, dtype=float)
        t = np.asarray(self.thickness_mm, dtype=float)
        return np.pi / 6.0 * ((d + 2.0 * t) ** 3 - d**3)

    @property
    def ept_shell_mm3(self) -> np.ndarray:
        d = np.asarray(self.diameters_mm, dtype=float)
        psi = np.clip(np.asarray(self.sphericity, dtype=float), *_PSI_CLIP)
        t = np.asarray(self.thickness_mm, dtype=float)
        d_eff = d / np.sqrt(psi)
        return np.pi / 6.0 * ((d_eff + 2.0 * t) ** 3 - d_eff**3)

    def closure_rel(self) -> float:
        if self.v_excess_mm3 <= 0:
            return 0.0
        return float(self.ept_demand_mm3.sum() / self.v_excess_mm3 - 1.0)

    def select(self, index) -> FilmField:
        ix = np.asarray(index)
        return FilmField(
            wc=self.wc,
            mode=self.mode,
            packing=self.packing,
            phi_star=self.phi_star,
            domain_volume_mm3=self.domain_volume_mm3,
            t_min_mm=self.t_min_mm,
            alpha=self.alpha,
            t_max_mm=self.t_max_mm,
            d_start_mm=self.d_start_mm,
            thickness_mm=self.thickness_mm[ix],
            diameters_mm=self.diameters_mm[ix],
            sphericity=self.sphericity[ix],
            bare_volume_mm3=self.bare_volume_mm3[ix],
            v_excess_mm3=self.v_excess_mm3,
            capped=self.capped,
            alloc=self.alloc,
            alloc_n=self.alloc_n,
            alloc_beta=self.alloc_beta,
            alloc_t_max_mm=self.alloc_t_max_mm,
        )

    def summary(self) -> dict:
        t = np.asarray(self.thickness_mm, dtype=float) * 1000.0
        return {
            "wc": float(self.wc),
            "mode": self.mode,
            "packing": float(self.packing),
            "phi_star": float(self.phi_star),
            "t_min_um": float(self.t_min_mm * 1000.0),
            "t_max_um": float(self.t_max_mm * 1000.0),
            "t_median_um": float(np.median(t)),
            "t_p10_um": float(np.percentile(t, 10)),
            "t_p90_um": float(np.percentile(t, 90)),
            "t_min_alloc_um": float(t.min()),
            "n_at_t_min": int(np.sum(t <= self.t_min_mm * 1000.0 + 1e-09)),
            "alloc": str(self.alloc),
            "alloc_n": float(self.alloc_n),
            "alloc_beta": float(self.alloc_beta),
            "alloc_t_max_um": None
            if not np.isfinite(self.alloc_t_max_mm)
            else float(self.alloc_t_max_mm * 1000.0),
            "alpha": float(self.alpha),
            "d_start_mm": float(self.d_start_mm),
            "capped": bool(self.capped),
            "v_excess_mm3": float(self.v_excess_mm3),
            "ept_demand_mm3": float(self.ept_demand_mm3.sum()),
            "closure_rel": self.closure_rel(),
            "sphere_shell_mm3": float(self.sphere_shell_mm3.sum()),
            "mainline_shell_mm3": float(self.mainline_shell_mm3.sum()),
            "ept_shell_mm3": float(self.ept_shell_mm3.sum()),
            "surface_basis": "pi d^2 / psi",
        }


RHO_CEMENT_G_PER_CM3 = 3.15
RHO_WATER_G_PER_CM3 = 1.0


def packing_at_wc(
    wc: float,
    *,
    reference_wc: float,
    reference_packing: float,
    aggregate_volume_mm3: float,
) -> float:
    if float(reference_wc) <= 0.0 or not 0.0 < float(reference_packing) < 1.0:
        raise ValueError("packing_at_wc: need 0 < reference_wc and 0 < packing < 1")
    v_agg = float(aggregate_volume_mm3)
    if v_agg <= 0.0:
        raise ValueError("packing_at_wc: aggregate_volume_mm3 must be > 0")
    mc = (
        (1.0 - float(reference_packing))
        / float(reference_packing)
        * v_agg
        / (1.0 / RHO_CEMENT_G_PER_CM3 + float(reference_wc))
    )
    v_paste = mc * (1.0 / RHO_CEMENT_G_PER_CM3 + float(wc))
    return float(v_agg / (v_agg + v_paste))


def film_field(
    diameters_mm: np.ndarray,
    sphericities: np.ndarray | None = None,
    *,
    wc: float,
    packing: float,
    domain_volume_mm3: float,
    mode: str = "mortar_pft",
    phi_star: float | None = None,
    t_max_bound_um: float | None = None,
    bare_volumes_mm3: np.ndarray | None = None,
    flat: bool = False,
    t_min_um: float | None = None,
    alloc: str = "flat",
    alloc_n: float = 2.0,
    alloc_beta: float = float("nan"),
    alloc_t_max_um: float | None = None,
) -> FilmField:
    d = np.asarray(diameters_mm, dtype=float)
    if d.ndim != 1 or d.size == 0:
        raise ValueError("diameters_mm must be a non-empty 1-D array")
    psi = (
        np.ones_like(d)
        if sphericities is None
        else np.asarray(sphericities, dtype=float)
    )
    if psi.shape != d.shape:
        raise ValueError(f"sphericity shape {psi.shape} != diameters {d.shape}")
    bare = (
        np.pi / 6.0 * d**3
        if bare_volumes_mm3 is None
        else np.asarray(bare_volumes_mm3, dtype=float)
    )
    if phi_star is None:
        from laguerre_core.packing.solver_core.paste_film._pft import (
            _SEGMENTED_DEFAULTS,
        )

        phi_eff = float(_SEGMENTED_DEFAULTS[str(mode)]["phi_star"])
        bound_um = float(_SEGMENTED_DEFAULTS[str(mode)]["t_max_bound_um"])
    else:
        phi_eff = float(phi_star)
        bound_um = float(t_max_bound_um if t_max_bound_um is not None else 120.0)
    v_paste = float(domain_volume_mm3) * (1.0 - float(packing))
    v_filling = float(bare.sum()) * (1.0 - phi_eff) / phi_eff
    v_excess = max(v_paste - v_filling, 0.0)
    psi_c = np.clip(psi, *_PSI_CLIP)
    t_itz = resolve_t_min_um(str(mode), t_min_um)[0] * 0.001
    if alloc_t_max_um is None:
        t_alloc_cap_mm = None
    else:
        t_alloc_cap_mm = float(alloc_t_max_um) * 0.001
        if not np.isfinite(t_alloc_cap_mm) or t_alloc_cap_mm <= 0.0:
            raise ValueError(
                f"film_field: alloc_t_max_um must be finite and positive, got {alloc_t_max_um!r}"
            )
        if str(alloc) not in ("thickness_power", "volume_power"):
            raise ValueError(
                "film_field: alloc_t_max_um only applies to 'thickness_power' / 'volume_power'"
            )
    if flat:
        area = np.pi * d**2 / psi_c
        tot = float(area.sum())
        if tot <= 0:
            raise ValueError("film_field(flat=True): zero surface area")
        if t_min_um is None and (wc is None or float(wc) <= 0.0):
            t_star = v_excess / tot
        else:
            t_star = max(v_excess / tot, t_itz)
        if str(alloc) == "flat":
            t = np.full_like(d, t_star)
            t_max = t_star
        elif str(alloc) == "thickness_power":
            from laguerre_core.free_domain._film_budget import reallocate_film_budget

            if v_excess <= 0.0:
                raise ValueError(
                    "film_field(alloc='thickness_power'): V_excess must be positive"
                )
            if not np.isfinite(float(alloc_beta)) or float(alloc_beta) < 0.0:
                raise ValueError(
                    f"film_field(alloc='thickness_power'): alloc_beta must be finite and >= 0, got {alloc_beta!r}"
                )
            t = reallocate_film_budget(
                area,
                d,
                float(v_excess),
                alpha=float(alloc_beta),
                t_min_mm=t_itz,
                t_max_mm=t_alloc_cap_mm,
            )
            t_max = float(t.max())
        elif str(alloc) == "volume_power":
            from laguerre_core.free_domain._film_budget import (
                reallocate_film_budget_volume,
            )

            if v_excess <= 0.0:
                raise ValueError(
                    "film_field(alloc='volume_power'): V_excess must be positive"
                )
            t = reallocate_film_budget_volume(
                area,
                d,
                psi_c,
                float(v_excess),
                n=float(alloc_n),
                t_min_mm=t_itz,
                t_max_mm=t_alloc_cap_mm,
            )
            t_max = float(t.max())
        else:
            raise ValueError(
                f"film_field: unknown alloc {alloc!r}; use 'flat', 'thickness_power' or 'volume_power'"
            )
        return FilmField(
            wc=float(wc) if wc else 0.0,
            mode="flat_pft",
            packing=float(packing),
            phi_star=phi_eff,
            domain_volume_mm3=float(domain_volume_mm3),
            t_min_mm=t_itz,
            alpha=0.0,
            t_max_mm=t_max,
            d_start_mm=float("nan"),
            thickness_mm=t,
            diameters_mm=d,
            sphericity=psi_c,
            bare_volume_mm3=bare,
            v_excess_mm3=float(v_excess),
            capped=bool(
                t_alloc_cap_mm is not None
                and float(t.max()) >= t_alloc_cap_mm - 1e-12
                or t_max > bound_um / 1000.0
            ),
            alloc=str(alloc),
            alloc_n=float(alloc_n),
            alloc_beta=float(alloc_beta),
            alloc_t_max_mm=float("nan")
            if t_alloc_cap_mm is None
            else float(t_alloc_cap_mm),
        )
    kwargs: dict = {}
    if phi_star is not None:
        kwargs["phi_star"] = float(phi_star)
    if t_max_bound_um is not None:
        kwargs["t_max_bound_um"] = float(t_max_bound_um)
    if t_min_um is not None:
        kwargs["t_min_um"] = float(t_min_um)
    res = compute_coating_segmented(
        d,
        mode=str(mode),
        domain_volume_mm3=float(domain_volume_mm3),
        packing_density=float(packing),
        water_cement_ratio=float(wc),
        bare_volumes=bare,
        sphericity=psi,
        **kwargs,
    )
    t = np.asarray(res.coating_mm, dtype=float)
    return FilmField(
        wc=float(wc),
        mode=str(mode),
        packing=float(packing),
        phi_star=phi_eff,
        domain_volume_mm3=float(domain_volume_mm3),
        t_min_mm=float(res.t_0_mm),
        alpha=float(res.alpha),
        t_max_mm=float(t.max()),
        d_start_mm=float(res.t_0_mm) / float(res.alpha)
        if float(res.alpha) > 0
        else float("nan"),
        thickness_mm=t,
        diameters_mm=d,
        sphericity=psi_c,
        bare_volume_mm3=bare,
        v_excess_mm3=float(v_excess),
        capped=bool(abs(float(t.max()) - bound_um / 1000.0) < 1e-12),
        alloc="ramped",
        alloc_n=float("nan"),
        alloc_beta=float("nan"),
        alloc_t_max_mm=float("nan"),
    )


def hull_surface_area_mm2(verts: np.ndarray, faces: np.ndarray) -> float:
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    tri = v[f]
    return float(
        0.5
        * np.linalg.norm(
            np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1
        ).sum()
    )


def _edge_dihedral_terms(verts: np.ndarray, faces: np.ndarray) -> tuple[float, int]:
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n, _ = mesh_planes(v, f)
    edges: dict[tuple[int, int], list[int]] = {}
    for fi, face in enumerate(f):
        k = len(face)
        for a in range(k):
            i, j = (int(face[a]), int(face[(a + 1) % k]))
            edges.setdefault((min(i, j), max(i, j)), []).append(fi)
    total = 0.0
    used = 0
    for (i, j), fs in edges.items():
        if len(fs) != 2:
            continue
        n1, n2 = (n[fs[0]], n[fs[1]])
        cos_int = float(np.clip(-np.dot(n1, n2), -1.0, 1.0))
        theta = np.pi - np.arccos(cos_int)
        total += float(np.linalg.norm(v[i] - v[j])) * float(theta)
        used += 1
    return (total, used)


def shell_volume_minkowski_mm3(
    verts: np.ndarray, faces: np.ndarray, t_mm: float
) -> float:
    t = float(t_mm)
    if t < 0:
        raise ValueError("shell thickness must be >= 0")
    area = hull_surface_area_mm2(verts, faces)
    edge_term, _ = _edge_dihedral_terms(verts, faces)
    return float(area * t + 0.5 * edge_term * t**2 + 4.0 * np.pi / 3.0 * t**3)


def shell_volume_reserved_mm3(
    verts: np.ndarray, faces: np.ndarray, t_mm: float
) -> float:
    from scipy.spatial import ConvexHull

    v, f = offset_polytope(
        np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64), float(t_mm)
    )
    if len(v) < 4:
        return 0.0
    return float(
        ConvexHull(v).volume - ConvexHull(np.asarray(verts, dtype=float)).volume
    )


def homothetic_clearance_mm(
    verts: np.ndarray, faces: np.ndarray, alpha: float
) -> float:
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    n, d = mesh_planes(v, f)
    c = v.mean(axis=0)
    dist = np.abs(n @ c - d)
    return float((float(alpha) - 1.0) * dist.min())


def pair_shell_margin_mm(
    hull_gap_mm: np.ndarray, t_mm: np.ndarray, pairs: np.ndarray
) -> np.ndarray:
    p = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    g = np.asarray(hull_gap_mm, dtype=float).reshape(-1)
    t = np.asarray(t_mm, dtype=float)
    if g.size != len(p):
        raise ValueError(f"{g.size} gaps vs {len(p)} pairs")
    return g - (t[p[:, 0]] + t[p[:, 1]])


def build_film_obstacles(
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    hulls,
    field: FilmField,
    *,
    basis: str = "thickness",
    texture_reserve_mm: float | np.ndarray = 0.0,
):
    from laguerre_core.free_domain._hull import build_hull_obstacles

    hulls = list(hulls)
    if len(hulls) != len(field.thickness_mm):
        raise ValueError(
            f"{len(hulls)} hulls vs {len(field.thickness_mm)} film values — the film must be sliced to the bodies it certifies (FilmField.select)"
        )
    if basis not in ("thickness", "budget"):
        raise ValueError(f"unknown film basis {basis!r}; use 'thickness' or 'budget'")
    t = np.asarray(field.thickness_mm, dtype=float)
    if basis == "budget":
        a_hull = np.array(
            [
                hull_surface_area_mm2(
                    np.asarray(h.vertices, dtype=float),
                    np.asarray(h.faces, dtype=np.int64),
                )
                for h in hulls
            ]
        )
        t = t * (np.asarray(field.surface_area_mm2, dtype=float) / a_hull)
    reserves = np.maximum(
        t, np.broadcast_to(np.asarray(texture_reserve_mm, dtype=float), t.shape)
    )
    obs = build_hull_obstacles(center, rot, semi, hulls, alpha=1.0, offset_mm=reserves)
    return (obs, certify_shells(field, hulls), reserves)


def allocate_facet_film(
    face_areas: np.ndarray,
    half_gaps: np.ndarray,
    budget_mm3: float,
    *,
    tol: float = 1e-12,
) -> dict:
    a = np.asarray(face_areas, dtype=float)
    h = np.maximum(np.asarray(half_gaps, dtype=float), 0.0)
    if a.shape != h.shape:
        raise ValueError(f"face_areas {a.shape} != half_gaps {h.shape}")
    if np.any(a < 0.0):
        raise ValueError("face areas must be >= 0")
    budget = max(float(budget_mm3), 0.0)
    full = float((a * h).sum())
    if full <= budget or full <= 0.0:
        return {
            "t_mm": h,
            "level_mm": float(h.max()) if h.size else 0.0,
            "spent_mm3": full,
            "shortfall_mm3": max(budget - full, 0.0),
            "capped": bool(budget > full + tol),
        }
    lo, hi = (0.0, float(h.max()))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float((a * np.minimum(h, mid)).sum()) < budget:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    lam = 0.5 * (lo + hi)
    t = np.minimum(h, lam)
    return {
        "t_mm": t,
        "level_mm": float(lam),
        "spent_mm3": float((a * t).sum()),
        "shortfall_mm3": 0.0,
        "capped": False,
    }


def build_film_obstacles_facet(
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    hulls,
    facet_thickness,
    *,
    texture_reserve_mm: float | np.ndarray = 0.0,
):
    from laguerre_core.free_domain._hull import build_hull_obstacles
    from laguerre_core.free_domain._polytope import unique_face_planes

    hulls = list(hulls)
    if len(facet_thickness) != len(hulls):
        raise ValueError(f"{len(facet_thickness)} facet fields vs {len(hulls)} hulls")
    tex = np.broadcast_to(np.asarray(texture_reserve_mm, dtype=float), (len(hulls),))
    reserves_facet: list[np.ndarray] = []
    rows: list[dict] = []
    for j, (h, t_k) in enumerate(zip(hulls, facet_thickness, strict=True)):
        v = np.asarray(h.vertices, dtype=float)
        f = np.asarray(h.faces, dtype=np.int64)
        _, _, area, tri_face = unique_face_planes(v, f)
        t_k = np.asarray(t_k, dtype=float)
        if t_k.shape != area.shape:
            raise ValueError(f"body {j}: facet field {t_k.shape} != faces {area.shape}")
        if np.any(t_k < 0.0):
            raise ValueError(f"body {j}: facet thickness must be >= 0")
        res = np.maximum(t_k, float(tex[j]))
        reserves_facet.append(res)
        rows.append(
            {
                "body": int(j),
                "n_faces": int(len(area)),
                "area_mm2": float(area.sum()),
                "film_area_mm3": float((area * t_k).sum()),
                "t_min_um": float(t_k.min()) * 1000.0 if len(t_k) else 0.0,
                "t_median_um": float(np.median(t_k)) * 1000.0 if len(t_k) else 0.0,
                "t_max_um": float(t_k.max()) * 1000.0 if len(t_k) else 0.0,
                "n_faces_at_zero_film": int((t_k <= 0.0).sum()),
                "texture_reserve_um": float(tex[j]) * 1000.0,
                "reserve_min_um": float(res.min()) * 1000.0 if len(res) else 0.0,
                "reserve_median_um": float(np.median(res)) * 1000.0
                if len(res)
                else 0.0,
                "reserve_max_um": float(res.max()) * 1000.0 if len(res) else 0.0,
            }
        )
    obs = build_hull_obstacles(
        center, rot, semi, hulls, alpha=1.0, offset_mm=reserves_facet
    )
    cert = {
        "n_bodies": len(hulls),
        "per_body": rows,
        "n_bodies_with_zero_film_face": int(
            sum((r["n_faces_at_zero_film"] > 0 for r in rows))
        ),
        "film_area_mm3": float(sum((r["film_area_mm3"] for r in rows))),
        "reserve_min_um": float(min((r["reserve_min_um"] for r in rows)))
        if rows
        else 0.0,
        "reserve_median_um": float(np.median([r["reserve_median_um"] for r in rows]))
        if rows
        else 0.0,
        "reserve_max_um": float(max((r["reserve_max_um"] for r in rows)))
        if rows
        else 0.0,
        "obstacle_volume_mm3": float(obs.volume.sum()),
        "C1_facet_clearance_exact": True,
        "C5_has_zero_film_face": bool(
            any((r["n_faces_at_zero_film"] > 0 for r in rows))
        ),
    }
    return (obs, cert, reserves_facet)


@dataclass(frozen=True)
class ShellCertificate:
    n_bodies: int
    t_min_mm: float
    t_max_mm: float
    demand_model_mm3: float
    demand_hull_mm3: float
    minkowski_shell_mm3: float
    reserved_shell_mm3: float
    reserve_overhead_rel: float
    min_normal_clearance_mm: float
    min_pair_margin_mm: float | None
    pair_margin_p05_mm: float | None
    volume_closure_rel: float
    capped: bool
    per_body: tuple[dict, ...] = ()

    @property
    def ok(self) -> bool:
        c1 = self.min_normal_clearance_mm >= -1e-12
        c2 = self.min_pair_margin_mm is None or self.min_pair_margin_mm >= -1e-09
        c4a = self.reserve_overhead_rel >= -1e-09
        return bool(c1 and c2 and c4a)

    def to_dict(self) -> dict:
        d = {
            "n_bodies": int(self.n_bodies),
            "film_t_min_um": float(self.t_min_mm * 1000.0),
            "film_t_max_um": float(self.t_max_mm * 1000.0),
            "capped": bool(self.capped),
            "demand_model_mm3": float(self.demand_model_mm3),
            "demand_hull_mm3": float(self.demand_hull_mm3),
            "minkowski_shell_mm3": float(self.minkowski_shell_mm3),
            "reserved_shell_mm3": float(self.reserved_shell_mm3),
            "reserve_overhead_rel": float(self.reserve_overhead_rel),
            "min_normal_clearance_um": float(self.min_normal_clearance_mm * 1000.0),
            "hull_vs_model_demand_rel": float(self.volume_closure_rel),
            "C1_shell_in_obstacle": bool(self.min_normal_clearance_mm >= -1e-12),
            "C4a_reserve_is_superset": bool(self.reserve_overhead_rel >= -1e-09),
            "ok": self.ok,
        }
        if self.min_pair_margin_mm is not None:
            d["min_pair_margin_um"] = float(self.min_pair_margin_mm * 1000.0)
            d["pair_margin_p05_um"] = float(self.pair_margin_p05_mm * 1000.0)
            d["C2_shells_disjoint"] = bool(self.min_pair_margin_mm >= -1e-09)
        return d


def certify_shells(
    field: FilmField,
    hulls,
    *,
    reserved: bool = True,
    hull_gap_mm: np.ndarray | None = None,
    pairs: np.ndarray | None = None,
    budget_mm3: float | None = None,
    per_body: bool = False,
) -> ShellCertificate:
    t = np.asarray(field.thickness_mm, dtype=float)
    if len(t) != len(hulls):
        raise ValueError(f"{len(t)} film values vs {len(hulls)} hulls")
    from scipy.spatial import ConvexHull

    demand_model = float(field.ept_demand_mm3.sum())
    budget = float(demand_model if budget_mm3 is None else budget_mm3)
    demand_hull = 0.0
    closure_rel = 0.0
    mint = minr = 0.0
    clears: list[float] = []
    rows: list[dict] = []
    for k, (h, ti) in enumerate(zip(hulls, t, strict=True)):
        v = np.asarray(h.vertices, dtype=float)
        f = np.asarray(h.faces, dtype=np.int64)
        if len(v) == 0 or len(f) == 0:
            continue
        ti = float(ti)
        mink = shell_volume_minkowski_mm3(v, f, ti)
        mint += mink
        vo, fo = offset_polytope(v, f, ti)
        vol_hull = float(ConvexHull(v).volume)
        vol_obs = float(ConvexHull(vo).volume) if len(vo) >= 4 else vol_hull
        resc = max(vol_obs - vol_hull, 0.0)
        if reserved:
            minr += resc
        n0, d0 = mesh_planes(v, f)
        no, do = mesh_planes(vo, fo)
        cos = np.clip(n0 @ no.T, -1.0, 1.0)
        idx = np.argmax(cos, axis=1)
        clear = float(np.min(do[idx] - d0))
        clears.append(clear)
        if per_body:
            d_eq = (6.0 * vol_hull / np.pi) ** (1.0 / 3.0)
            rows.append(
                {
                    "body": int(k),
                    "t_um": ti * 1000.0,
                    "d_equivalent_mm": float(d_eq),
                    "hull_volume_mm3": vol_hull,
                    "hull_area_mm2": hull_surface_area_mm2(v, f),
                    "minkowski_shell_mm3": float(mink),
                    "reserved_shell_mm3": float(resc),
                    "reserve_overhead_rel": float(resc / mink - 1.0)
                    if mink > 0
                    else 0.0,
                    "ept_demand_mm3": float(np.pi * (d_eq / np.sqrt(0.68)) ** 2 * ti),
                    "min_normal_clearance_um": clear * 1000.0,
                }
            )
        demand_hull += hull_surface_area_mm2(v, f) * ti
    min_clear = float(np.min(clears)) if clears else 0.0
    closure_rel = float(demand_hull / budget - 1.0) if budget > 0 else 0.0
    pair_min = pair_p05 = None
    if hull_gap_mm is not None and pairs is not None:
        margin = pair_shell_margin_mm(hull_gap_mm, t, pairs)
        pair_min = float(margin.min())
        pair_p05 = float(np.percentile(margin, 5))
    return ShellCertificate(
        n_bodies=int(len(hulls)),
        t_min_mm=float(field.t_min_mm),
        t_max_mm=float(field.t_max_mm),
        demand_model_mm3=demand_model,
        demand_hull_mm3=float(demand_hull),
        minkowski_shell_mm3=float(mint),
        reserved_shell_mm3=float(minr),
        reserve_overhead_rel=float(minr / mint - 1.0) if mint > 0 else 0.0,
        min_normal_clearance_mm=min_clear,
        min_pair_margin_mm=pair_min,
        pair_margin_p05_mm=pair_p05,
        volume_closure_rel=closure_rel,
        capped=bool(field.capped),
        per_body=tuple(rows),
    )
