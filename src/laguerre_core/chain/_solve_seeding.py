from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import sys
import time
from pathlib import Path
from typing import NamedTuple
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
from laguerre_core.free_domain import ObstacleSet
from laguerre_core.free_domain._alexandrov_bridge import free_domain_spec
from laguerre_core.free_domain._clip import (
    body_volume_in_domain,
    box_domain_limits,
    free_domain_target_scale,
)
from laguerre_core.free_domain._place import body_violations, place_fines_in_free_domain
from laguerre_core.surface_texture._body_envelope import body_semi_axes
from laguerre_core.chain._script_log import log
from laguerre_core.chain._solve_caliber import (
    _room_coating_from_film,
    film_diameters,
    table_rows_from_slots,
)
from laguerre_core.chain._solve_cli import (
    _DIRECT_HULL_SOURCES,
    VIRTUAL_CORE_RADIUS_FACTOR_DEFAULT,
)

COARSE_D = 2.36
_FALLBACK_OVERLAP_RATIO: float = 0.25


class BodyPlacement(NamedTuple):
    obs: ObstacleSet
    bare_semi: np.ndarray
    coarse: pd.DataFrame
    sub: pd.DataFrame
    hulls: list | None = None
    extra: dict | None = None
    exclude: ObstacleSet | None = None
    film_mm: np.ndarray | None = None


def _paste_core_sizing(
    tgt_v: np.ndarray,
    omega_free: float,
    *,
    demand_fine_mm3: float | None,
    tgt_f_table_mm3: float,
) -> tuple[np.ndarray, np.ndarray, float, str]:
    tgt_v = np.asarray(tgt_v, dtype=float)
    if demand_fine_mm3 is None or not np.isfinite(float(demand_fine_mm3)):
        claim, basis = (float(tgt_f_table_mm3), "table target")
    else:
        claim, basis = (float(demand_fine_mm3), "film residual")
    if claim > float(omega_free) * (1.0 + 1e-09):
        raise SystemExit(
            f"seeding ledger over-committed: fine claim {claim:.2f} mm³ > |Ω'| {float(omega_free):.2f} mm³ — coarse coating, fine cell targets and the mortar reserve must use one film field; refusing to continue"
        )
    scale = max((float(omega_free) - claim) / max(float(tgt_v.sum()), 1e-30), 0.0)
    _seed_total = float(tgt_f_table_mm3) + float(tgt_v.sum()) * scale
    if _seed_total > float(omega_free) * (1.0 + 1e-09):
        raise SystemExit(
            f"seeding ledger over-committed: fine target {float(tgt_f_table_mm3):.2f} + mortar reserve {float(tgt_v.sum()) * scale:.2f} = {_seed_total:.2f} mm³ > |Ω'| {float(omega_free):.2f} mm³ — fine targets and film demand are not the same ledger; rebuild the fine targets with the same allocation law; refusing to continue"
        )
    tgt_v = tgt_v * scale
    rad_v = (3.0 * tgt_v / (4.0 * np.pi)) ** (1.0 / 3.0)
    return (tgt_v, rad_v, scale, basis)


def _film_consistent_seed_targets(
    tgt_f: np.ndarray, demand_fine_mm3: float
) -> tuple[np.ndarray, float]:
    tgt = np.asarray(tgt_f, dtype=float).copy()
    total = float(tgt.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise SystemExit(
            "fine seed target volumes sum to non-positive -- abnormal checkpoint caliber; refusing"
        )
    scale = float(demand_fine_mm3) / total
    if not np.isfinite(scale) or scale <= 0.0:
        raise SystemExit(
            f"invalid fine seed target scale factor ({scale!r}) -- fine film demand {float(demand_fine_mm3):.2f} mm³ against checkpoint target {total:.2f} mm³ is unusable; refusing"
        )
    return (tgt * scale, scale)


def _omega_free_budget(box: float, obs: ObstacleSet) -> float:
    limits = box_domain_limits(
        {"type": "box", "limits": np.array([[0.0, float(box)]] * 3)}
    )
    return float(box) ** 3 - float(body_volume_in_domain(obs, limits).sum())


def _fine_film_demand_vector(
    table,
    ids,
    vol_row: np.ndarray,
    real_idx: np.ndarray,
    fine: np.ndarray,
    diam: np.ndarray,
    cfg,
) -> np.ndarray:
    _pos = np.full(len(real_idx), -1, dtype=np.int64)
    _pos[np.asarray(real_idx, np.int64)] = np.arange(len(real_idx), dtype=np.int64)
    _row_f = _pos[np.flatnonzero(fine)]
    if (_row_f < 0).any():
        raise SystemExit(
            "fine stations contain rows missing from `real_idx` -- mask caliber mismatch; refusing"
        )
    if "particle_id" in ids.columns:
        _pid_row = np.asarray(ids["particle_id"], np.int64)
    else:
        _pid_row = np.asarray(table["particle_id"], np.int64)
    _d_ids = np.asarray(ids["target_diameter"], float)
    _d_tab = np.asarray(table["target_diameter"], float)
    if len(_d_tab) != len(_d_ids) or np.abs(_d_tab - _d_ids).max() > 1e-12:
        raise SystemExit(
            "sampling table and per_particle.csv row orders disagree (diameter fingerprint mismatch) -- do not match particle_id by position; align the two files first"
        )
    _pid_f = _pid_row[_row_f]
    _coat_f, _ = _room_coating_from_film(table, _pid_f, np.ones(len(_pid_f), bool), cfg)
    _psi_f = (
        table.set_index("particle_id")
        .reindex(_pid_f)["Geometry_Sphericity"]
        .to_numpy(float)
    )
    if not np.isfinite(_psi_f).all():
        raise SystemExit(
            "fine film demand needs every particle_id from the sampling table (missing row = refuse)"
        )
    _area_f = np.pi * np.asarray(diam[fine], float) ** 2 / np.maximum(_psi_f, 1e-06)
    return np.asarray(vol_row, float)[_row_f] + _area_f * np.asarray(_coat_f, float)


def _fine_film_demand_mm3(
    table,
    ids,
    vol_row: np.ndarray,
    real_idx: np.ndarray,
    fine: np.ndarray,
    diam: np.ndarray,
    cfg,
) -> float:
    return float(
        _fine_film_demand_vector(table, ids, vol_row, real_idx, fine, diam, cfg).sum()
    )


def _film_field_table(
    table,
    box: float,
    wc: float,
    t_min_um: float | None = None,
    alloc: str = "flat",
    alloc_n: float = 2.0,
    alloc_beta: float = float("nan"),
    alloc_t_max_um: float | None = None,
):
    from laguerre_core.free_domain._film_field import film_field

    d = film_diameters(table)
    psi = (
        np.asarray(table["Geometry_Sphericity"], dtype=float)
        if "Geometry_Sphericity" in table.columns
        else np.ones_like(d)
    )
    v = np.asarray(table["target_volume"], dtype=float)
    return film_field(
        d,
        psi,
        wc=float(wc),
        packing=float(v.sum() / float(box) ** 3),
        domain_volume_mm3=float(box) ** 3,
        bare_volumes_mm3=v,
        flat=True,
        t_min_um=t_min_um,
        alloc=str(alloc),
        alloc_n=float(alloc_n),
        alloc_beta=float(alloc_beta),
        alloc_t_max_um=None if alloc_t_max_um is None else float(alloc_t_max_um),
    )


def _flat_t_star(table, box: float, wc: float, t_min_um: float | None = None) -> float:
    return float(
        _film_field_table(table, float(box), float(wc), t_min_um).thickness_mm[0]
    )


def _coarse_film_thickness(
    *,
    table: pd.DataFrame,
    box: float,
    wc: float | None,
    t_min_um: float | None = None,
    coarse_ids: np.ndarray | None = None,
    alloc: str = "flat",
    alloc_n: float = 2.0,
    alloc_beta: float = float("nan"),
    alloc_t_max_um: float | None = None,
) -> tuple[np.ndarray, dict]:
    if wc is None or float(wc) <= 0.0:
        raise SystemExit(
            "`--hull-source synth` V_coated caliber is unified on the flat film field t*: `--film-field-wc` (production = 0.38) and `--film-regime flat` are required; refusing a constant film thickness as a substitute"
        )
    f = _film_field_table(
        table,
        float(box),
        float(wc),
        t_min_um,
        alloc,
        alloc_n,
        alloc_beta,
        alloc_t_max_um,
    )
    t_all = np.asarray(f.thickness_mm, dtype=float)
    if coarse_ids is None:
        t_c = np.full(1, float(t_all[0]))
    else:
        ser = pd.Series(t_all, index=np.asarray(table["particle_id"], dtype=np.int64))
        t_c = ser.reindex(np.asarray(coarse_ids, dtype=np.int64)).to_numpy(float)
        if not np.isfinite(t_c).all():
            raise SystemExit(
                "coarse paste-film thickness needs every coarse-end particle_id from the table (missing row = refuse)"
            )
    t_p50 = float(np.median(t_c))
    return (
        t_c,
        {
            "t_bar_source": "film_field_volume_power"
            if str(alloc) != "flat"
            else "film_field_flat",
            "t_bar_um": t_p50 * 1000.0,
            "reserve_um_min": float(t_c.min()) * 1000.0,
            "reserve_um_max": float(t_c.max()) * 1000.0,
            "n_at_t_min": int(np.sum(t_c <= float(f.t_min_mm) + 1e-12)),
            "budget_mm3": float(f.v_excess_mm3),
            "closure_rel": float(f.closure_rel()),
            "film_alloc": str(alloc),
            "alloc_n": float(alloc_n),
            "alloc_beta": float(alloc_beta),
            "alloc_t_max_um": None if alloc_t_max_um is None else float(alloc_t_max_um),
            "film_field_wc": float(wc),
            "film_field_t_min_um": None if t_min_um is None else float(t_min_um),
        },
    )


def _synth_coated_hulls(
    *,
    vol: np.ndarray,
    elo: np.ndarray,
    fla: np.ndarray,
    psi_surf: np.ndarray,
    film_mm: float | np.ndarray,
    library_dir: str,
    seed: int,
    alpha: float,
    subdiv: int,
) -> list:
    from laguerre_core.free_domain._carve import icosphere
    from laguerre_core.free_domain._coarse_coating import aggregate_area, coated_volumes
    from laguerre_core.free_domain._shape_library import build_synth_hulls
    from laguerre_core.free_domain._surface_spectrum import radial_from_mesh

    d_eq = (6.0 * np.asarray(vol, float) / np.pi) ** (1.0 / 3.0)
    area_c = aggregate_area(d_eq, np.asarray(psi_surf, float))
    v_coated = coated_volumes(
        bare_volumes_mm3=np.asarray(vol, float), areas_mm2=area_c, film_mm=film_mm
    )
    hulls = build_synth_hulls(
        v_coated,
        elo,
        fla,
        sphericities=np.asarray(psi_surf, float),
        library_dir=str(library_dir),
        seed=int(seed),
        envelope_ratio=float(alpha),
    )
    dirs, _faces = icosphere(int(subdiv))
    for k, h in enumerate(hulls):
        radii = np.asarray(
            radial_from_mesh(
                dirs,
                np.asarray(h.vertices, float),
                np.asarray(h.faces, np.int64),
                np.zeros(3),
            ),
            float,
        )
        if not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
            raise SystemExit(
                f"--hull-source synth: template {k}: the {len(dirs)}-direction radial field is invalid (non-finite or <= 0)"
            )
        h.target["surface_radii"] = radii
        h.target["surface_dirs"] = dirs
        h.target["surface_offset"] = np.zeros(3)
    return hulls


class _ExcludeHull(NamedTuple):
    vertices: np.ndarray
    faces: np.ndarray
    envelope_ratio_required: float

    @property
    def volume(self) -> float:
        from laguerre_core.free_domain._polytope import mesh_volume

        return abs(
            float(
                mesh_volume(
                    np.asarray(self.vertices, float), np.asarray(self.faces, np.int64)
                )
            )
        )

    @property
    def sphericity(self) -> float:
        from laguerre_core.free_domain._polytope import mesh_area

        a = float(
            mesh_area(
                np.asarray(self.vertices, float), np.asarray(self.faces, np.int64)
            )
        )
        return float(
            np.pi ** (1.0 / 3.0) * (6.0 * self.volume) ** (2.0 / 3.0) / max(a, 1e-30)
        )

    @property
    def target(self) -> dict:
        return {}


def _build_exclude_from_mesh(
    path: str, center: np.ndarray, rot: np.ndarray, bare: np.ndarray, *, box: float
) -> tuple[ObstacleSet, dict]:
    from laguerre_core.free_domain import build_hull_obstacles

    n_body = len(center)
    z = np.load(path)
    for key in ("excl_ptr", "excl_verts", "excl_faces"):
        if key not in z.files:
            raise SystemExit(f"{path}: exclude mesh needs `{key}`")
    ptr = np.asarray(z["excl_ptr"], np.int64)
    verts = np.asarray(z["excl_verts"], float)
    faces = np.asarray(z["excl_faces"], np.int64)
    if len(ptr) != n_body + 1:
        raise SystemExit(
            f"{path}: excl_ptr has {len(ptr)} entries, expected {n_body + 1} (the exclusion must be sliced to the placed bodies, in spec order)"
        )
    hulls: list[_ExcludeHull] = []
    for i in range(n_body):
        v = verts[ptr[i] : ptr[i + 1]]
        sel = (faces[:, 0] >= ptr[i]) & (faces[:, 0] < ptr[i + 1])
        f = faces[sel] - ptr[i]
        if len(v) < 4 or len(f) < 4:
            raise SystemExit(
                f"{path}: body {i} exclusion mesh is degenerate ({len(v)} verts, {len(f)} tris)"
            )
        ratio = float(
            np.linalg.norm(v / np.asarray(bare[i], float)[None, :], axis=1).max()
        )
        hulls.append(_ExcludeHull(vertices=v, faces=f, envelope_ratio_required=ratio))
    obs = build_hull_obstacles(center, rot, bare, hulls, alpha=1.0, offset_mm=0.0)
    info = {
        "exclude_mesh": str(path),
        "retain_f": float(np.asarray(z["retain_f"])[0])
        if "retain_f" in z.files
        else None,
        "n_bodies": int(n_body),
        "exclude_volume_mm3": float(obs.volume.sum()),
        "exclude_envelope_ratio_median": float(
            np.median([h.envelope_ratio_required for h in hulls])
        ),
    }
    return (obs, info)


def _obstacle_nonoverlap_report(obs: ObstacleSet, *, log_pairs: int = 8) -> dict:
    from scipy.spatial import cKDTree
    from laguerre_core.free_domain._place_hulls import HullContact

    out = {
        "obstacle_min_gap_mm": float("inf"),
        "obstacle_min_pair": None,
        "obstacle_overlap_pairs": [],
        "obstacle_nonoverlap_ok": True,
        "obstacle_nonoverlap_measured_on": "obstacle_O",
        "obstacle_n_pairs_checked": 0,
    }
    n = int(obs.n)
    if n < 2:
        return out
    if obs.n_poly != n:
        raise SystemExit(
            f"obstacle non-overlap certificate needs an all-polytope obstacle set ({obs.n_poly}/{n} are polytopes)"
        )
    center = np.asarray(obs.center, dtype=float)
    rot = np.asarray(obs.rot, dtype=float)
    reach = np.asarray(obs.reach_radius, dtype=float)
    pairs = np.asarray(
        cKDTree(center).query_pairs(float(2.0 * reach.max()), output_type="ndarray"),
        dtype=np.int64,
    ).reshape(-1, 2)
    if len(pairs):
        _dc = np.linalg.norm(center[pairs[:, 0]] - center[pairs[:, 1]], axis=1)
        pairs = pairs[_dc <= reach[pairs[:, 0]] + reach[pairs[:, 1]] + 1e-12]
    out["obstacle_n_pairs_checked"] = int(len(pairs))
    if not len(pairs):
        return out
    pverts = np.asarray(obs.poly_verts, dtype=float)
    pvptr = np.asarray(obs.poly_vptr, dtype=np.int64)
    pfptr = np.asarray(obs.poly_fptr, dtype=np.int64)
    pfaces = np.asarray(obs.poly_faces, dtype=np.int64)
    semi = np.asarray(obs.semi, dtype=float)
    meshes = []
    for j in range(n):
        v0, v1 = (int(pvptr[j]), int(pvptr[j + 1]))
        f0, f1 = (int(pfptr[j]), int(pfptr[j + 1]))
        meshes.append(
            (
                np.array(pverts[v0:v1] * semi[j], dtype=float, copy=True),
                np.array(pfaces[f0:f1] - v0, dtype=np.int64, copy=True),
            )
        )
    contact = HullContact(meshes, film=0.0, n_dirs=162)
    contact.rebuild(np.arange(n), center, rot)
    gap = np.empty(len(pairs), dtype=float)
    for k in range(len(pairs)):
        i, j = (int(pairs[k, 0]), int(pairs[k, 1]))
        gap[k], _ = contact.pair_certificate(i, rot[i], center[i], j, rot[j], center[j])
    for k in np.flatnonzero(gap < 0.0):
        i, j = (int(pairs[k, 0]), int(pairs[k, 1]))
        gap[k], _ = contact.best_pair_gap(i, rot[i], center[i], j, rot[j], center[j])
    worst = int(np.argmin(gap))
    over = np.flatnonzero(gap < 0.0)
    order = over[np.argsort(gap[over])]
    out.update(
        {
            "obstacle_min_gap_mm": float(gap[worst]),
            "obstacle_min_pair": [int(pairs[worst, 0]), int(pairs[worst, 1])],
            "obstacle_overlap_pairs": [
                [int(pairs[k, 0]), int(pairs[k, 1]), float(-gap[k]) * 1000.0]
                for k in order
            ],
            "obstacle_nonoverlap_ok": bool(gap[worst] >= 0.0),
        }
    )
    _head = ", ".join(
        (
            f"({i},{j}) {d:.1f}"
            for i, j, d in out["obstacle_overlap_pairs"][: int(log_pairs)]
        )
    )
    log(
        f"[wrap] obstacle non-overlap certificate (measures O = P⊕s itself, pairwise projected gap lower bound, film=0): min {float(gap[worst]) * 1000.0:+.2f} µm over {len(pairs)} pairs @ {out['obstacle_min_pair']}, {len(over)} interpenetrating"
        + (
            f" (depth µm, descending: {_head}{(' …' if len(over) > int(log_pairs) else '')})"
            if len(over)
            else ""
        )
    )
    return out


def _load_wrap_hulls(
    path: str, bare: np.ndarray
) -> tuple[list[_ExcludeHull], list[tuple[np.ndarray, np.ndarray]], float]:
    z = np.load(path)
    for key in (
        "excl_ptr",
        "excl_verts",
        "excl_faces",
        "conv_ptr",
        "conv_verts",
        "conv_faces",
    ):
        if key not in z.files:
            raise SystemExit(
                f"{path}: wrap artifact lacks `{key}` (conv_* required: the placement body is the bare convex hull, not the coated body itself)"
            )
    ptr = np.asarray(z["excl_ptr"], np.int64)
    verts = np.asarray(z["excl_verts"], float)
    faces = np.asarray(z["excl_faces"], np.int64)
    cptr = np.asarray(z["conv_ptr"], np.int64)
    cverts = np.asarray(z["conv_verts"], float)
    cfaces = np.asarray(z["conv_faces"], np.int64)
    n_body = len(bare)
    if len(ptr) != n_body + 1 or len(cptr) != n_body + 1:
        raise SystemExit(
            f"{path}: excl_ptr {len(ptr)} entries / conv_ptr {len(cptr)} != this run's {n_body} coarse bodies"
        )
    skins = np.asarray(z["skin_mm"], float) if "skin_mm" in z.files else None
    if skins is None or len(skins) != n_body:
        raise SystemExit(
            f"{path}: missing `skin_mm` ({n_body} entries) -- explicit film thickness unavailable"
        )
    if skins.min() <= 0.0:
        raise SystemExit(
            f"{path}: a skin thickness is <= 0 (min {skins.min() * 1000.0:.3f} µm) -- that is no film; refusing it as an obstacle body"
        )
    wraps: list[_ExcludeHull] = []
    convs: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_body):
        v = verts[ptr[i] : ptr[i + 1]]
        sel = (faces[:, 0] >= ptr[i]) & (faces[:, 0] < ptr[i + 1])
        f = faces[sel] - ptr[i]
        cv = cverts[cptr[i] : cptr[i + 1]]
        csel = (cfaces[:, 0] >= cptr[i]) & (cfaces[:, 0] < cptr[i + 1])
        cf = cfaces[csel] - cptr[i]
        if min(len(v), len(f), len(cv), len(cf)) < 4:
            raise SystemExit(
                f"{path}: body {i} coated body or bare convex hull is degenerate"
            )
        ratio = float(
            np.linalg.norm(v / np.asarray(bare[i], float)[None, :], axis=1).max()
        )
        wraps.append(_ExcludeHull(vertices=v, faces=f, envelope_ratio_required=ratio))
        convs.append((cv, cf))
    return (wraps, convs, skins)


def _wrap_artifact_meta(path: str) -> dict:
    z = np.load(path)
    meta: dict = {}
    for key in ("shape_mode", "band", "beta", "n_bodies", "source_table"):
        if key not in z.files:
            continue
        v = np.asarray(z[key]).reshape(-1)
        meta[key] = v[0].item() if v.size else None
    return meta


def _load_wrap_base_hulls(
    path: str, bare: np.ndarray
) -> tuple[list[_ExcludeHull], np.ndarray, dict]:
    z = np.load(path)
    _wraps, convs, skins = _load_wrap_hulls(path, bare)
    if all((k in z.files for k in ("relief_ptr", "relief_verts"))):
        rp = np.asarray(z["relief_ptr"], np.int64)
        rv = np.asarray(z["relief_verts"], float)
        if len(rp) != len(convs) + 1:
            raise SystemExit(f"{path}: relief_ptr and conv_* body counts disagree")
        for i, (cv, _cf) in enumerate(convs):
            eq = ConvexHull(np.asarray(cv, float)).equations
            rel = rv[rp[i] : rp[i + 1]]
            residual = np.max(eq[:, :3] @ rel.T + eq[:, 3, None])
            scale = max(float(np.linalg.norm(cv, axis=1).max()), 1.0)
            if float(residual) > 1e-08 * scale:
                raise SystemExit(
                    f"{path}: body {i} relief_* is outside the conv_* hull (max halfspace residual {float(residual):.6g} mm); regenerate the coarse artifact from the same origin"
                )
    elif str(_wrap_artifact_meta(path).get("shape_mode") or "") == "sh_spectrum_solid":
        raise SystemExit(
            f"{path}: SH spectrum artifact lacks relief_*, so coverage of the final delivery surface cannot be proven"
        )
    bases: list[_ExcludeHull] = []
    for i, (cv, cf) in enumerate(convs):
        ratio = float(
            np.linalg.norm(
                np.asarray(cv, float) / np.asarray(bare[i], float)[None, :], axis=1
            ).max()
        )
        bases.append(
            _ExcludeHull(
                vertices=np.asarray(cv, float),
                faces=np.asarray(cf, np.int64),
                envelope_ratio_required=ratio,
            )
        )
    return (bases, skins, _wrap_artifact_meta(path))


def _assert_wrap_spectrum_family(path: str, meta: dict) -> None:
    family = str(meta.get("shape_mode") or meta.get("band") or "")
    if family == "sh_spectrum_solid":
        return
    raise SystemExit(
        f"`--hull-source spectrum` + `--coarse-wrap-mesh {path}`: artifact self-declares shape family {family!r}, which is not a spectrum synthetic body (the SH emitter writes shape_mode/band = 'sh_spectrum_solid').  A library artifact (no shape_mode) with `--hull-source spectrum` makes solve place library hulls while carve delivers SH relief => placed body and delivery surface are not the same particle.  For library delivery use `--hull-source library` (under wrap it does not enter geometry); for SH synthetic delivery use the artifact written by the SH emitter with --emit-conv."
    )


def place_bodies(
    table: pd.DataFrame,
    ids: pd.DataFrame,
    *,
    inflate: float,
    film: float,
    box: float,
    seed: int,
    obstacle_inflate: float = 1.1,
    obstacle_shape: str = "hull",
    hull_source: str = "spectrum",
    coarse_shell_mm: float = 0.113,
    library_source: str = "LS-coarse",
    synth_library_dir: str = "data/Synthetic_Library/Voronoi_Affine_Faceted_Coarse_v3",
    spectrum_size_bin: str = "",
    spectrum_mode: str = "prototype",
    spectrum_subdiv: int = 3,
    spectrum_registry: str = "",
    spectrum_donor_level: str = "cell",
    spectrum_donor_rotation_deg: float = 0.0,
    spectrum_psi_weight: float = 2.0,
    spectrum_hull_psi_weight: float = 2.0,
    hull_vertices: int = 60,
    hull_placement: str = "direct",
    hull_n_dirs: int = 162,
    hull_exact_cert: bool = False,
    hull_restarts: int = 3,
    hull_batch: int = 4096,
    hull_max_batches: int = 200,
    hull_top_k: int = 12,
    hull_n_repair_probe: int = 8,
    hull_orient_tries: int = 1,
    box_mode: str = "bound_sphere",
    film_field_wc: float | None = None,
    film_t_min_um: float | None = None,
    film_basis: str = "thickness",
    film_regime: str = "ramped",
    film_alloc: str = "flat",
    film_alloc_n: float = 2.0,
    film_alloc_beta: float = float("nan"),
    film_alloc_t_max_um: float | None = None,
    texture_reserve_mm: float = 0.0,
    film_extra_mm: float = 0.0001,
    exclude_mesh: str = "",
    coarse_surface_mesh: str = "",
    coarse_wrap_mesh: str = "",
) -> BodyPlacement:
    coarse = ids[ids.target_diameter >= COARSE_D].reset_index(drop=True)
    _rows_c = table_rows_from_slots(
        table, coarse.global_particle_idx, label="coarse global_particle_idx"
    )
    sub = table.iloc[_rows_c].reset_index(drop=True)
    vol = np.asarray(coarse.bare_target_volume, dtype=float)
    _vol_tab = np.asarray(table["target_volume"], dtype=float)[_rows_c]
    if _vol_tab.shape != vol.shape or not np.allclose(
        _vol_tab, vol, rtol=1e-09, atol=1e-12
    ):
        raise SystemExit(
            "coarse global_particle_idx disagrees with sampling-table row order (bare volume fingerprint mismatch) -- refusing to match by position"
        )
    elo = np.asarray(coarse.target_elongation, dtype=float)
    fla = np.asarray(coarse.target_flatness, dtype=float)
    psi_surf_t = (
        np.asarray(sub["Geometry_Sphericity"], dtype=float)
        if "Geometry_Sphericity" in sub.columns
        else None
    )
    psi_hull_t = (
        np.asarray(sub["Geometry_Sphericity_hull"], dtype=float)
        if "Geometry_Sphericity_hull" in sub.columns
        else None
    )
    if psi_surf_t is not None and (not np.isfinite(psi_surf_t).all()):
        log(
            f"hull shapes: {int((~np.isfinite(psi_surf_t)).sum())}/{len(psi_surf_t)} coarse targets have no table sphericity; those fall back to the donor-pool median"
        )
    if psi_hull_t is not None and int(np.isfinite(psi_hull_t).sum()) not in (
        0,
        len(psi_hull_t),
    ):
        log(
            f"hull shapes: convex-hull psi target present for {int(np.isfinite(psi_hull_t).sum())}/{len(psi_hull_t)} coarse targets"
        )
    _spectrum_requested_bin = ""
    _spectrum_cell_key = ""
    _spectrum_cell_rung = ""
    _spectrum_donor_n = 0
    alpha = float(obstacle_inflate)
    hulls = None
    _coating_extra: dict | None = None
    _film_by_body: np.ndarray | None = None
    _wrap_mode = bool(coarse_wrap_mesh)
    _wrap_base_is_bare = False
    _wrap_bodies: list[tuple[np.ndarray, np.ndarray]] | None = None
    _wrap_skin: np.ndarray | None = None
    _wrap_skin_min = 0.0
    _wrap_meta: dict = {}
    if str(obstacle_shape) != "hull":
        raise SystemExit(
            f"coarse placement is convex-polytope only: --obstacle-shape '{obstacle_shape}' packed an ellipsoid envelope, which is retired. Use --obstacle-shape hull --hull-placement direct."
        )
    if str(hull_source) not in _DIRECT_HULL_SOURCES:
        raise SystemExit(
            f"--hull-source '{hull_source}' has no direct polytope route: the SH family ('sh') existed only to fill a near-ellipsoid that the placement then circumscribed. Available: {', '.join(sorted(_DIRECT_HULL_SOURCES))}."
        )
    if str(hull_source) == "library" and (not coarse_surface_mesh):
        log(
            "⚠ --hull-source library: coarse aggregates will be delivered as **smooth convex hulls** (MTD≡0, solidity≡1.0); surface texture will not appear on the delivered bodies. The default 'spectrum' delivers measured surfaces; unless this is an archive/control arm, drop this flag."
        )
    if str(hull_placement) != "direct":
        raise SystemExit(
            f"--hull-placement '{hull_placement}' packs a circumscribing ellipsoid; only 'direct' (the polytopes themselves) is supported."
        )
    if obstacle_shape == "hull" and hull_source == "spectrum" and coarse_wrap_mesh:
        hulls, _wrap_skin, _wrap_meta = _load_wrap_base_hulls(
            str(coarse_wrap_mesh),
            np.stack(
                [
                    body_semi_axes(float(vol[k]), float(elo[k]), float(fla[k]))
                    for k in range(len(vol))
                ]
            ),
        )
        _assert_wrap_spectrum_family(str(coarse_wrap_mesh), _wrap_meta)
        _wrap_bodies = [
            (np.asarray(h.vertices, float), np.asarray(h.faces, np.int64))
            for h in hulls
        ]
        _wrap_base_is_bare = True
        _wrap_skin_min = float(np.asarray(_wrap_skin, float).min())
        _ratio_bare = float(np.median([h.envelope_ratio_required for h in hulls]))
        log(
            f"hull shapes: spectrum library -- this run's synthetic body = `--coarse-wrap-mesh` artifact '{Path(str(coarse_wrap_mesh)).name}' (shape_mode {_wrap_meta.get('shape_mode')!r}, β {_wrap_meta.get('beta')}, {_wrap_meta.get('n_bodies')} bodies); `hulls` = artifact `conv_*` = conv(delivered solid relief_*): {len(hulls)} bodies, median envelope ratio {_ratio_bare:.3f}; film = explicit per-body skin_mm ({_wrap_skin_min * 1000.0:.1f} µm); obstacles O = P ⊕ s are computed live by the solve side (the solve side's build_spectrum_hulls is not recomputed: another generator, measured hull volumes differ from the delivery surface by 13–26 %)"
        )
        if hull_placement != "direct":
            raise SystemExit(
                f"--hull-source spectrum needs --hull-placement direct: an angular surface's circumscribing ellipsoid reserves c^3 = {_ratio_bare**3:.1f}x the body volume"
            )
    elif obstacle_shape == "hull" and hull_source == "bank":
        from laguerre_core.free_domain._hull_bank import (
            bank_from_points,
            hull_from_bank,
        )

        rng_b = np.random.default_rng(int(seed) + 99)
        n_b = 4000
        bank = bank_from_points(
            rng_b.uniform(0.05, 0.95, size=(n_b, 3)), box=1.0, seed=seed
        )
        psi_t = (
            np.asarray(coarse.target_sphericity, dtype=float)
            if "target_sphericity" in coarse.columns
            else np.full(len(coarse), np.nan)
        )
        hulls = [
            hull_from_bank(
                bank,
                float(vol[k]),
                float(elo[k]),
                float(fla[k]),
                None if not np.isfinite(psi_t[k]) else float(psi_t[k]),
            )
            for k in range(len(coarse))
        ]
        ratio = float(np.median([h.envelope_ratio_required for h in hulls]))
        log(
            f"hull shapes: Laguerre bank ({len(bank)} entries, {n_b} Voronoi sites) -> {len(hulls)} hulls, median envelope ratio {ratio:.3f}, median facet share {np.median([h.target.get('bank_max_face_share', np.nan) for h in hulls]):.3f}; coarse shell = normal offset {coarse_shell_mm * 1000.0:.0f} um"
        )
        if hull_placement != "direct":
            raise SystemExit(
                f"--hull-source bank needs --hull-placement direct: an angular hull's circumscribing ellipsoid reserves c^3 = {ratio**3:.1f}x the hull volume"
            )
    elif obstacle_shape == "hull" and hull_source == "synth":
        from laguerre_core.free_domain._coarse_coating import aggregate_area

        if str(film_regime) != "flat":
            raise SystemExit(
                f"--hull-source synth: V_coated caliber is unified on the flat film field t*; current --film-regime={film_regime!r}; pass --film-regime flat (production = flat)"
            )
        _psi_t = (
            np.asarray(psi_surf_t, float)
            if psi_surf_t is not None
            else np.full(len(vol), np.nan)
        )
        _area_c = np.asarray(
            aggregate_area(
                (6.0 * np.asarray(vol, float) / np.pi) ** (1.0 / 3.0), _psi_t
            ),
            float,
        )
        _t_c, _t_info = _coarse_film_thickness(
            table=table,
            box=float(box),
            wc=None if film_field_wc is None else float(film_field_wc),
            t_min_um=film_t_min_um,
            coarse_ids=np.asarray(sub["particle_id"], dtype=np.int64),
            alloc=str(film_alloc),
            alloc_n=float(film_alloc_n),
            alloc_beta=float(film_alloc_beta),
            alloc_t_max_um=None
            if film_alloc_t_max_um is None
            else float(film_alloc_t_max_um),
        )
        hulls = _synth_coated_hulls(
            vol=np.asarray(vol, float),
            elo=elo,
            fla=fla,
            psi_surf=_psi_t,
            film_mm=_t_c,
            library_dir=str(synth_library_dir),
            seed=int(seed),
            alpha=1.1,
            subdiv=int(spectrum_subdiv),
        )
        ratio = float(np.median([h.envelope_ratio_required for h in hulls]))
        _vc = np.array([float(h.target["volume"]) for h in hulls], float)
        _coating_extra = {
            "caliber": "V_coated = V_bare + t_i·A_bare (obstacle/room volume only; delivered aggregate volume = V_bare)",
            "t_bar_um": float(np.median(_t_c)) * 1000.0,
            **_t_info,
            "film_regime": str(film_regime),
            "film_alloc": str(film_alloc),
            "alloc_n": float(film_alloc_n),
            "alloc_beta": float(film_alloc_beta),
            "alloc_t_max_um": None
            if film_alloc_t_max_um is None
            else float(film_alloc_t_max_um),
            "bare_volume_total_mm3": float(np.sum(vol)),
            "coated_volume_total_mm3": float(_vc.sum()),
            "area_total_coarse_mm2": float(_area_c.sum()),
            "library_dir": str(synth_library_dir),
        }
        log(
            f"hull shapes: **synthetic library** '{synth_library_dir}' -> {len(hulls)} hulls(obstacles sized to V_coated: t median = {float(np.median(_t_c)) * 1000.0:.2f} µm [{float(_t_c.min()) * 1000.0:.1f}, {float(_t_c.max()) * 1000.0:.1f}], ΣV_bare {np.sum(vol):.1f} → ΣV_coated {float(_vc.sum()):.1f} mm³, Δ = {float(_vc.sum() - np.sum(vol)):.1f} mm³); median facet share {np.median([h.target.get('library_max_facet_share', np.nan) for h in hulls]):.3f}, median hull sphericity {np.median([h.sphericity for h in hulls]):.4f}, envelope ratio {ratio:.3f}; film source = {_t_info.get('t_bar_source')}"
        )
        _film_by_body = np.asarray(_t_c, float)
        if hull_placement != "direct":
            raise SystemExit("--hull-source synth needs --hull-placement direct")
    elif obstacle_shape == "hull" and hull_source == "library":
        from laguerre_core.free_domain._shape_library import build_library_hulls

        hulls = build_library_hulls(
            vol,
            elo,
            fla,
            source=str(library_source),
            seed=int(seed),
            envelope_ratio=alpha,
        )
        ratio = float(np.median([h.envelope_ratio_required for h in hulls]))
        log(
            f"hull shapes: real library '{library_source}' -> {len(hulls)} hulls, median facet share {np.median([h.target.get('library_max_facet_share', np.nan) for h in hulls]):.3f} (SH family 0.010), median hull sphericity {np.median([h.sphericity for h in hulls]):.4f} (SH 0.907), median envelope ratio {ratio:.3f}, alpha {alpha:g}"
        )
        if hull_placement != "direct":
            raise SystemExit(
                f"--hull-source library needs --hull-placement direct: an angular hull's circumscribing ellipsoid reserves c^3 = {ratio**3:.1f}x the hull volume"
            )
    elif obstacle_shape == "hull" and hull_source == "spectrum":
        from laguerre_core.free_domain._surface_spectrum import (
            SurfaceSpectrumRegistry,
            build_spectrum_hulls,
        )

        _reg = SurfaceSpectrumRegistry.load(spectrum_registry or None)
        _requested_bin = str(spectrum_size_bin or "")
        if not _requested_bin:
            from laguerre_core.free_domain._surface_spectrum import spectrum_size_bin_of

            _b = spectrum_size_bin_of(np.asarray(coarse.target_diameter, dtype=float))
            _vals = [str(x) for x in _b if x is not None]
            if _vals:
                _uniq, _cnt = np.unique(_vals, return_counts=True)
                _requested_bin = str(_uniq[int(np.argmax(_cnt))])
                if len(_uniq) > 1:
                    log(
                        f"hull shapes: coarse targets span {len(_uniq)} spectrum bins {dict(zip(_uniq.tolist(), _cnt.tolist(), strict=False))}; requesting the dominant '{_requested_bin}'"
                    )
        hulls = build_spectrum_hulls(
            vol,
            elo,
            fla,
            psi_surf_t,
            sphericities_hull=psi_hull_t,
            source=str(library_source),
            size_bin=_requested_bin or None,
            subdiv=int(spectrum_subdiv),
            mode=str(spectrum_mode),
            seed=int(seed),
            registry=_reg,
            envelope_ratio=alpha,
            donor_level=str(spectrum_donor_level),
            donor_rotation_deg=float(spectrum_donor_rotation_deg),
            psi_weight=float(spectrum_psi_weight),
            hull_psi_weight=float(spectrum_hull_psi_weight),
        )
        ratio = float(np.median([h.envelope_ratio_required for h in hulls]))
        _cell = _reg.resolve(str(library_source), _requested_bin or None)
        _spectrum_requested_bin = str(_requested_bin)
        _spectrum_cell_key = str(_cell.key)
        _spectrum_cell_rung = str(_cell.rung)
        _spectrum_donor_n = int(_cell.n_proto)
        if _requested_bin and _cell.rung != "source+bin":
            _r = np.asarray(_cell.proto_r_eq, float)
            _rr = np.asarray(coarse.target_diameter, float) / 2.0
            log(
                f"⚠ spectrum donor bin DEGRADED: requested '{_requested_bin}' has no cell for source '{library_source}' -> using cell '{_cell.key}' (rung {_cell.rung}, level {_cell.level}, n_proto {_cell.n_proto}, donor r_eq {np.nanmin(_r):.2f}-{np.nanmax(_r):.2f} mm vs target r_eq {np.nanmin(_rr):.2f}-{np.nanmax(_rr):.2f} mm)"
            )
        _tgt_s = np.array(
            [h.target.get("spectrum_target_psi", np.nan) for h in hulls], float
        )
        _got_s = np.array([h.target.get("spectrum_psi", np.nan) for h in hulls], float)
        _tgt_h = np.array(
            [h.target.get("spectrum_target_hull_psi", np.nan) for h in hulls], float
        )
        _got_h = np.array([h.sphericity for h in hulls], float)

        def _err(a, b):
            if not np.isfinite(b).any():
                return "n/a"
            return f"{np.nanmedian(np.abs(a - b) / np.maximum(b, 1e-09)) * 100:.2f}%"

        log(
            f"hull shapes: spectrum library '{_cell.key}' (rung {_cell.rung}, n_proto {_cell.n_proto}, mode {spectrum_mode}, subdiv {spectrum_subdiv}, donor rotation <= {float(spectrum_donor_rotation_deg):g} deg, psi weights {float(spectrum_psi_weight):g}/{float(spectrum_hull_psi_weight):g}) -> {len(hulls)} surfaces, median envelope ratio {ratio:.3f}, median facet share {np.median([h.target.get('spectrum_facet_share', np.nan) for h in hulls]):.3f}, median V_hull/V0 {np.median([h.target.get('spectrum_hull_ratio', np.nan) for h in hulls]):.3f}; target->delivered median rel err: surface psi {_err(_got_s, _tgt_s)}, hull psi {_err(_got_h, _tgt_h)}"
        )
        if hull_placement != "direct":
            raise SystemExit(
                f"--hull-source spectrum needs --hull-placement direct: an angular surface's circumscribing ellipsoid reserves c^3 = {ratio**3:.1f}x the body volume"
            )
    if _wrap_mode and (not _wrap_base_is_bare):
        _bare_for_ratio = np.stack(
            [
                body_semi_axes(float(vol[k]), float(elo[k]), float(fla[k]))
                for k in range(len(vol))
            ]
        )
        hulls, _wrap_bodies, _wrap_skin = _load_wrap_hulls(
            str(coarse_wrap_mesh), _bare_for_ratio
        )
        _wrap_skin_min = float(np.asarray(_wrap_skin, float).min())
        log(
            f"[wrap] coarse wrap mesh takes over the obstacle base: {len(hulls)} coated convex bodies as obstacles, bare hulls as placement bodies (explicit film {_wrap_skin_min * 1000.0:.1f} µm; delivered solid ⊂ coated body)"
        )
        if hull_source != "library":
            log(
                f"⚠ `--hull-source {hull_source}` and `--coarse-wrap-mesh` were both given: the synthesis above does **not** enter geometry (placement bodies = the artifact's bare hulls `conv(delivered solid)`, obstacles = coated bodies); the delivery surface is decided by `--coarse-surface-mesh`. The shape source is `film_exclusion.wrap_mesh` / `run.json::config.{{coarse_wrap_mesh,shape_mode}}`."
            )
    if hulls is not None:
        from laguerre_core.free_domain._place_hulls import place_hulls

        if hull_source == "bank":
            from laguerre_core.free_domain._hull_bank import offset_polytope

            bodies = [
                offset_polytope(
                    np.asarray(h.vertices, dtype=float),
                    np.asarray(h.faces, dtype=np.int64),
                    float(coarse_shell_mm),
                )
                for h in hulls
            ]
        elif hull_source == "synth":
            bodies = [
                (
                    np.asarray(h.vertices, dtype=float),
                    np.asarray(h.faces, dtype=np.int64),
                )
                for h in hulls
            ]
            film_eff = float(film_extra_mm)
            log(
                f"film regime: synth obstacles = V_coated library templates, NO extra film (separation {float(film_extra_mm) * 1000.0:.2f} um); ΣV_coated {sum((float(h.volume) for h in hulls)):.2f} mm^3"
            )
        elif str(film_regime) == "flat" and film_field_wc is not None:
            from laguerre_core.free_domain._hull_bank import offset_polytope

            _t_star = _flat_t_star(table, box, film_field_wc, film_t_min_um)
            if _wrap_mode:
                bodies = list(_wrap_bodies or [])
                log(
                    f"film regime flat (wrap construction): place bare hulls `conv(delivered solid)`, film = explicit separation requirement {_wrap_skin_min * 1000.0:.1f} µm; obstacles = coated bodies `conv ⊕ s`"
                )
            elif hull_source == "spectrum":
                bodies = [
                    (
                        np.asarray(h.vertices, dtype=float),
                        np.asarray(h.faces, dtype=np.int64),
                    )
                    for h in hulls
                ]
                film_eff = float(_t_star) + float(film_extra_mm)
                log(
                    f"film regime flat: t* = {_t_star * 1000.0:.1f} um enforced as an EXPLICIT hull-to-hull separation on {len(hulls)} BARE hulls, not baked into the body (φ_place 0.2486 -> 0.2226)"
                )
            else:
                bodies = [
                    offset_polytope(
                        np.asarray(h.vertices, dtype=float),
                        np.asarray(h.faces, dtype=np.int64),
                        float(_t_star),
                    )
                    for h in hulls
                ]
                log(
                    f"film regime flat: t* = {_t_star * 1000.0:.1f} um applied as a normal offset to {len(hulls)} hulls (alpha route was {(alpha - 1.0) * 0.5 * float(np.median(np.asarray(table['target_diameter'], float))) * 1000.0:.1f} um median)"
                )
        else:
            bodies = [
                (
                    alpha * np.asarray(h.vertices, dtype=float),
                    np.asarray(h.faces, dtype=np.int64),
                )
                for h in hulls
            ]
        angular = hull_source in ("library", "spectrum", "synth")
        field_c = None
        cert = None
        reserves = None
        film_eff = float(film)
        if film_field_wc is not None:
            from laguerre_core.free_domain._film_field import build_film_obstacles

            field_all = _film_field_table(
                table,
                float(box),
                float(film_field_wc),
                film_t_min_um,
                str(film_alloc),
                float(film_alloc_n),
                float(film_alloc_beta),
                None if film_alloc_t_max_um is None else float(film_alloc_t_max_um),
            )
            field_c = field_all.select(
                np.asarray(coarse.global_particle_idx, dtype=int)
            )
            if hull_source == "spectrum" and str(film_regime) == "flat":
                film_eff = float(field_c.thickness_mm.max()) + float(film_extra_mm)
            else:
                film_eff = float(film_extra_mm)
            _alloc_note = (
                f"alloc {field_all.alloc}"
                + (
                    f"(n={field_all.alloc_n:g})"
                    if str(field_all.alloc) == "volume_power"
                    else ""
                )
                + (
                    f"(beta={field_all.alloc_beta:g})"
                    if str(field_all.alloc) == "thickness_power"
                    else ""
                )
                + (
                    f", t_cap={field_all.alloc_t_max_mm * 1000.0:g} um"
                    if np.isfinite(field_all.alloc_t_max_mm)
                    else ""
                )
            )
            log(
                f"film field w/c={film_field_wc} ({film_basis}): t={field_c.thickness_mm.min() * 1000.0:.1f}-{field_c.thickness_mm.max() * 1000.0:.1f} um on {len(field_c.thickness_mm)} coarse bodies, packing {field_all.packing:.4f}, closure {field_all.closure_rel():+.2e}, {_alloc_note}, extra clearance {film_eff * 1000.0:.2f} um"
            )
        if hull_source == "synth":
            film_eff = float(film_extra_mm)
        place_film: float | np.ndarray = film_eff
        if _wrap_mode:
            _wrap_skin_vec = np.asarray(_wrap_skin, dtype=float)
            film_eff = 2.0 * float(_wrap_skin_vec.max()) + float(film_extra_mm)
            place_film = _wrap_skin_vec + 0.5 * float(film_extra_mm)
            log(
                f"[wrap] placement bodies = bare hulls; explicit film = **pairwise s_i+s_j** (per body {_wrap_skin_vec.min() * 1000.0:.1f}-{_wrap_skin_vec.max() * 1000.0:.1f} µm) => the tightest pair requires >= {2.0 * float(_wrap_skin_vec.max()) * 1000.0:.1f} µm (the old caliber min(s)+ε = {(_wrap_skin_min + float(film_extra_mm)) * 1000.0:.1f} µm asked for half the requirement)"
            )
        placed_h = place_hulls(
            bodies,
            box=box,
            film=place_film,
            seed=seed,
            n_dirs=int(hull_n_dirs),
            exact_cert=bool(hull_exact_cert) or angular,
            cert_mode="sat" if angular else None,
            repair_mode="sat" if angular else None,
            touch_frac=0.6 if angular else 0.0,
            use_facets=hull_source == "bank",
            restarts=int(hull_restarts),
            batch=int(hull_batch),
            max_batches=int(hull_max_batches),
            top_k=int(hull_top_k),
            n_repair_probe=int(hull_n_repair_probe),
            orient_tries=int(hull_orient_tries),
            box_mode=str(box_mode),
        )
        if placed_h.failed:
            raise SystemExit(f"strict hull placement stranded {placed_h.failed}")
        if not placed_h.is_strict():
            _msg = f"hull placement min_F {placed_h.min_pair_f:.5f} < 1 (min gap {placed_h.min_pair_gap:.5f} mm vs pairwise basis, scalar {film_eff:.5f})"
            if not _wrap_mode:
                raise SystemExit(_msg)
            log(
                f"[wrap] ⚠ the placer's own film self-consistency check failed: {_msg} -- the certificate lower bound is conservative; the authoritative gate is the exact obstacle non-overlap below (measuring `O`), and failing the `O` gate raises `SystemExit`"
            )
        idx_h = np.argsort(np.asarray(placed_h.order))
        center = np.asarray(placed_h.centers, dtype=float)[idx_h]
        rot = np.asarray(placed_h.rot, dtype=float)[idx_h]
        bare = np.stack(
            [
                body_semi_axes(float(vol[k]), float(elo[k]), float(fla[k]))
                for k in range(len(vol))
            ]
        )
        from laguerre_core.free_domain import build_hull_obstacles

        if field_c is not None and _wrap_mode:
            obs = build_hull_obstacles(
                center,
                rot,
                bare,
                hulls,
                alpha=1.0,
                offset_mm=np.asarray(_wrap_skin, float) if _wrap_base_is_bare else 0.0,
            )
            cert, reserves = (None, np.asarray(_wrap_skin, float))
            log(
                f"[wrap] obstacle = coated body (`conv(delivered solid) ⊕ {_wrap_skin_min * 1000.0:.1f} µm`): {obs.n} bodies, volume {obs.volume.sum():.2f} mm3 => the delivered solid is contained body by body (the library delivery certificate); coarse-coarse paste gaps come from the explicit placement film"
            )
            exclude, exclude_info = (
                None,
                {
                    "wrap_mesh": str(coarse_wrap_mesh),
                    "skin_um_min": float(_wrap_skin_min * 1000.0),
                },
            )
        elif hull_source == "synth":
            obs = build_hull_obstacles(
                center, rot, bare, hulls, alpha=1.0, offset_mm=0.0
            )
            cert, reserves = (None, None)
            exclude, exclude_info = (None, {})
            log(
                f"film: synth => obstacles = the V_coated templates themselves (film is baked into the volume; no PFT field is stacked): {obs.n} bodies, volume {obs.volume.sum():.2f} mm3"
            )
        elif field_c is not None:
            obs, cert, reserves = build_film_obstacles(
                center,
                rot,
                bare,
                hulls,
                field_c,
                basis=str(film_basis),
                texture_reserve_mm=float(texture_reserve_mm),
            )
            log(
                f"film obstacles: reserve {reserves.min() * 1000.0:.1f}-{reserves.max() * 1000.0:.1f} um, obstacle volume {obs.volume.sum():.2f} mm3, C1 clearance {cert.min_normal_clearance_mm * 1000.0:.1f} um, shell demand {cert.demand_hull_mm3:.2f} mm3 vs model allocation {cert.demand_model_mm3:.2f} mm3"
            )
            exclude = None
            exclude_info: dict = {}
            if exclude_mesh:
                exclude, exclude_info = _build_exclude_from_mesh(
                    exclude_mesh, center, rot, bare, box=box
                )
                log(
                    f"exclude mesh {exclude_mesh}: {exclude.n} bodies, exclusion volume {exclude.volume.sum():.2f} mm3 (R0 obstacle {obs.volume.sum():.2f} mm3, released {obs.volume.sum() - exclude.volume.sum():.2f} mm3)"
                )
        else:
            obs = build_hull_obstacles(
                center,
                rot,
                bare,
                hulls,
                alpha=1.0 if hull_source in ("bank", "synth") else alpha,
                offset_mm=float(coarse_shell_mm)
                if hull_source == "bank"
                else np.asarray(_wrap_skin, float)
                if _wrap_base_is_bare
                else 0.0,
            )
            exclude, exclude_info = (None, {})
        obstacle_cert = _obstacle_nonoverlap_report(obs) if _wrap_mode else {}
        if obstacle_cert and (not obstacle_cert["obstacle_nonoverlap_ok"]):
            _bad = ", ".join(
                (
                    f"({i},{j}) {d:.1f} µm"
                    for i, j, d in obstacle_cert["obstacle_overlap_pairs"][:8]
                )
            )
            _tail = " …" if len(obstacle_cert["obstacle_overlap_pairs"]) > 8 else ""
            raise SystemExit(
                f"[wrap] obstacle non-overlap hard gate FAILED: min dist(O_i,O_j) = {float(obstacle_cert['obstacle_min_gap_mm']) * 1000.0:+.2f} µm @ {obstacle_cert['obstacle_min_pair']} < 0 => {len(obstacle_cert['obstacle_overlap_pairs'])} truly interpenetrating pairs (depth µm, descending: {_bad}{_tail}). Criterion: `O_i ∩ O_j = ∅ ⟺ dist(P_i,P_j) ≥ s_i+s_j` (spherical-offset identity; the written body is `offset_polytope`, which near vertices ⊋ the spherical offset, so `≥ s_i+s_j` is a necessary condition). `hull_min_gap_mm`/`hull_min_F` measure the placement body P against one-sided s, which is **not** this criterion. Refusing to write `result.npz` (exact non-overlap is the gate)."
            )
        _gate_note = (
            f"  ⚠ the min gap above measures the **placement body** `P = conv(delivered solid)`; the obstacle non-overlap **hard gate** (`O = P⊕s`) passed above: min {float(obstacle_cert['obstacle_min_gap_mm']) * 1000.0:+.2f} µm"
            if obstacle_cert
            else "  (non-wrap route: no obstacle_O gate)"
        )
        log(
            f"hull placement (direct): {placed_h.n} bodies in {placed_h.wall_s:.1f}s, phi {placed_h.phase_volume_fraction:.4f}, min gap {placed_h.min_pair_gap:.4f} mm (film basis {film_eff}), repaired {placed_h.n_repaired}, re-aimed {placed_h.n_reorient}"
            + _gate_note
        )
        if hull_source == "synth":
            _film_record = (
                None
                if field_c is None
                else {
                    "mode": "flat_pft_baked_v_coated",
                    "basis": str(film_basis),
                    "obstacle_base": "v_coated_template",
                    "extra_clearance_um": film_eff * 1000.0,
                    "reserve_um_median": float(
                        (_coating_extra or {}).get("t_bar_um") or 0.0
                    ),
                    "reserve_um_min": (_coating_extra or {}).get("reserve_um_min"),
                    "reserve_um_max": (_coating_extra or {}).get("reserve_um_max"),
                    "n_at_t_min": (_coating_extra or {}).get("n_at_t_min"),
                    "budget_mm3": (_coating_extra or {}).get("budget_mm3"),
                    "closure_rel": (_coating_extra or {}).get("closure_rel"),
                    "film_alloc": str(film_alloc),
                    "alloc_n": float(film_alloc_n),
                    "alloc_beta": float(film_alloc_beta),
                    "alloc_t_max_um": None
                    if film_alloc_t_max_um is None
                    else float(film_alloc_t_max_um),
                    "texture_reserve_um": float(texture_reserve_mm) * 1000.0,
                    "obstacle_volume_mm3": float(obs.volume.sum()),
                    "note": "V_coated = V_bare + t_i·A is obstacle/room volume only; obstacle = the template itself, no extra PFT shell",
                }
            )
        elif field_c is None:
            _film_record = None
        else:
            _film_record = {
                **field_c.summary(),
                **({} if cert is None else cert.to_dict()),
                "basis": str(film_basis),
                "obstacle_base": "wrap" if _wrap_mode else "hull_plus_t",
                "texture_reserve_um": float(texture_reserve_mm) * 1000.0,
                "extra_clearance_um": film_eff * 1000.0,
                "reserve_um_min": float(reserves.min()) * 1000.0,
                "reserve_um_median": float(np.median(reserves)) * 1000.0,
                "reserve_um_max": float(reserves.max()) * 1000.0,
                "obstacle_volume_mm3": float(obs.volume.sum()),
            }
        extra = {
            "hull_placement": "direct",
            "box_mode": str(box_mode),
            "hull_source": str(hull_source),
            **(
                {"coarse_coating": _coating_extra} if _coating_extra is not None else {}
            ),
            "library_source": str(library_source) if hull_source == "library" else "",
            "coarse_shell_mm": float(coarse_shell_mm) if hull_source == "bank" else 0.0,
            **(
                {
                    "hull_obstacle_base": "conv_delivered_plus_explicit_film",
                    "wrap_shape_mode": _wrap_meta.get("shape_mode"),
                    "wrap_beta": _wrap_meta.get("beta"),
                    "wrap_n_bodies": _wrap_meta.get("n_bodies"),
                    "wrap_source_table": _wrap_meta.get("source_table"),
                }
                if _wrap_base_is_bare
                else {}
            ),
            "hull_n_dirs": int(hull_n_dirs),
            "hull_exact_cert": bool(hull_exact_cert),
            "hull_search": {
                "restarts": int(hull_restarts),
                "batch": int(hull_batch),
                "max_batches": int(hull_max_batches),
                "top_k": int(hull_top_k),
                "n_repair_probe": int(hull_n_repair_probe),
                "orient_tries": int(hull_orient_tries),
            },
            "film_field": _film_record,
            "hull_min_gap_mm": float(placed_h.min_pair_gap),
            "hull_min_gap_measured_on": "placed_body_P",
            "hull_min_F": float(placed_h.min_pair_f),
            "hull_min_F_basis_film_mm": float(film_eff),
            "hull_film_basis": "pairwise_s_i_plus_s_j_plus_eps"
            if _wrap_mode
            else "scalar",
            "hull_film_pair_min_mm": float(
                2.0 * np.asarray(_wrap_skin, float).min() + float(film_extra_mm)
            )
            if _wrap_mode
            else float(film_eff),
            "hull_film_pair_max_mm": float(film_eff),
            **obstacle_cert,
            "hull_phase_volume_fraction": float(placed_h.phase_volume_fraction),
            "hull_placed_s": float(placed_h.wall_s),
            "hull_n_repaired": int(placed_h.n_repaired),
            "hull_n_reorient": int(placed_h.n_reorient),
            "hull_restarts": int(placed_h.restarts_used),
            "film_exclusion": exclude_info,
            "spectrum_requested_size_bin": _spectrum_requested_bin,
            "spectrum_cell_key": _spectrum_cell_key,
            "spectrum_cell_rung": _spectrum_cell_rung,
            "spectrum_donor_n_proto": _spectrum_donor_n,
        }
        return BodyPlacement(
            obs,
            bare,
            coarse,
            sub,
            hulls,
            extra=extra,
            exclude=exclude,
            film_mm=_film_by_body,
        )
    raise SystemExit("internal error: coarse placement built no hulls")


def repair_fines(
    pts: np.ndarray,
    rad: np.ndarray,
    obs: ObstacleSet,
    *,
    box: float,
    film: float,
    seed: int,
    rounds: int = 3,
    verbose: bool = True,
) -> dict:
    from scipy.spatial import cKDTree

    viol = body_violations(pts, rad, obs, film)
    log(f"film conflicts {int(viol.sum())} ({100 * viol.mean():.1f}%)")
    out = np.asarray(pts, dtype=float).copy()
    wall = 0.0
    ok = ~viol
    tree = cKDTree(out)
    for rnd in range(max(1, int(rounds))):
        if ok.all():
            break
        fixed = ok.copy()
        bad = np.flatnonzero(~ok)
        reach = 2.0 * (rad[bad] + film) + film
        for i, rr in zip(bad, reach, strict=True):
            for j in tree.query_ball_point(out[i], float(rr)):
                fixed[j] = False
        res = place_fines_in_free_domain(
            out,
            rad,
            obs,
            box=box,
            film=film,
            seed=seed + rnd,
            fixed=fixed,
            batch=512,
            tries=32 * (rnd + 1),
            max_batches=300,
            overlap_ratio=0.9,
            local_sigma=0.4,
            verbose=False,
        )
        out = res["points"]
        wall += float(res["wall_s"])
        ok = ~body_violations(out, rad, obs, film)
        log(
            f"  repair round {rnd + 1}: unfroze {int((~fixed).sum()) - int((~viol).sum())} blockers, placed {int(ok.sum())}/{len(out)}"
        )
    log(f"placed {int(ok.sum())}/{len(out)} with 0 film violations ({wall:.0f}s)")
    return {"points": out, "ok": ok, "wall_s": float(wall)}


class SeedGeometry(NamedTuple):
    pts: np.ndarray
    rad: np.ndarray
    tgt: np.ndarray
    fine_ids: np.ndarray
    is_virt: np.ndarray
    diam: np.ndarray
    dom: dict
    obs: ObstacleSet
    obs_tex: ObstacleSet
    placed: BodyPlacement
    n_drop: int
    scale: float
    w0_prev: np.ndarray | None


def seed_sites(
    cfg,
    ids: pd.DataFrame,
    is_real: np.ndarray,
    out: Path,
    pts_all: np.ndarray,
    table: pd.DataFrame,
    tgt_all: np.ndarray,
) -> SeedGeometry:
    if not (cfg.reuse_fines or cfg.virtual_cells or cfg.resume_ckpt):
        raise SystemExit(
            "seeding geometry has exactly three sources: `--reuse-fines <fine_seeds.npz>` (reuse an upstream seeding), `--virtual-cells` (recompute one RSA that includes the pure-paste cells), `--resume-ckpt <solve_checkpoint.npz>` (continue a run). With none of them the stations, radii and targets have nowhere to come from; refusing to continue."
        )
    placed = place_bodies(
        table,
        ids,
        inflate=cfg.inflate,
        film=cfg.film,
        box=cfg.box,
        seed=cfg.seed,
        obstacle_inflate=cfg.obstacle_inflate,
        obstacle_shape=cfg.obstacle_shape,
        hull_vertices=cfg.hull_vertices,
        hull_placement=cfg.hull_placement,
        hull_n_dirs=cfg.hull_n_dirs,
        hull_exact_cert=cfg.hull_exact_cert,
        hull_restarts=cfg.hull_restarts,
        hull_batch=cfg.hull_batch,
        hull_max_batches=cfg.hull_max_batches,
        hull_top_k=cfg.hull_top_k,
        hull_n_repair_probe=cfg.hull_n_repair_probe,
        hull_orient_tries=cfg.hull_orient_tries,
        box_mode=cfg.box_mode,
        hull_source=cfg.hull_source,
        library_source=cfg.library_source,
        synth_library_dir=cfg.synth_library_dir,
        coarse_shell_mm=cfg.coarse_shell_mm,
        spectrum_size_bin=cfg.spectrum_size_bin,
        spectrum_mode=cfg.spectrum_mode,
        spectrum_subdiv=cfg.spectrum_subdiv,
        spectrum_registry=cfg.spectrum_registry,
        spectrum_donor_level=cfg.spectrum_donor_level,
        spectrum_donor_rotation_deg=cfg.spectrum_donor_rotation_deg,
        spectrum_psi_weight=cfg.spectrum_psi_weight,
        spectrum_hull_psi_weight=cfg.spectrum_hull_psi_weight,
        film_field_wc=cfg.film_field_wc,
        film_t_min_um=getattr(cfg, "film_t_min_um", None),
        film_basis=cfg.film_basis,
        film_regime=getattr(cfg, "film_regime", "ramped"),
        film_alloc=getattr(cfg, "film_alloc", "flat"),
        film_alloc_n=float(getattr(cfg, "film_alloc_n", 2.0)),
        film_alloc_beta=float(getattr(cfg, "film_alloc_beta", float("nan"))),
        film_alloc_t_max_um=getattr(cfg, "film_alloc_t_max_um", None),
        texture_reserve_mm=cfg.texture_reserve_mm,
        film_extra_mm=cfg.film_extra_mm,
        exclude_mesh=getattr(cfg, "exclude_mesh", ""),
        coarse_surface_mesh=getattr(cfg, "coarse_surface_mesh", ""),
        coarse_wrap_mesh=getattr(cfg, "coarse_wrap_mesh", ""),
    )
    if placed.extra.get("film_field"):
        cfg.report_extra["film_field"] = dict(placed.extra["film_field"])
    if placed.extra.get("film_exclusion"):
        cfg.report_extra["film_exclusion"] = dict(placed.extra["film_exclusion"])
    if placed.extra.get("coarse_coating"):
        cfg.report_extra["coarse_coating"] = dict(placed.extra["coarse_coating"])
    obs_tex, coarse = (placed.obs, placed.coarse)
    obs = placed.exclude if placed.exclude is not None else placed.obs
    log(
        f"bodies {obs.n}  bare {4 / 3 * np.pi * np.prod(placed.bare_semi, axis=1).sum():.2f} mm^3  obstacle {obs.volume.sum():.2f} mm^3 ({100 * obs.volume.sum() / cfg.box**3:.2f}% of box, inflate {cfg.obstacle_inflate:g})"
    )
    real_idx = np.flatnonzero(is_real)
    keep_coarse = np.zeros(len(pts_all), dtype=bool)
    keep_coarse[real_idx[coarse.global_particle_idx.to_numpy()]] = True
    fine = is_real & ~keep_coarse
    diam = np.full(len(pts_all), np.nan)
    vol_row = np.asarray(ids["bare_target_volume"], dtype=float)
    diam[real_idx] = (6.0 * vol_row / np.pi) ** (1.0 / 3.0)
    n_drop = 0
    is_virt = np.zeros(0, dtype=bool)
    w0_prev: np.ndarray | None = None
    if cfg.reuse_fines and (not cfg.resume_ckpt):
        fz = np.load(cfg.reuse_fines)
        pts, rad, tgt, ok = (fz["points"], fz["radii"], fz["targets"], fz["ok"])
        fine_ids = (
            np.asarray(fz["fine_ids"], dtype=np.int64)
            if "fine_ids" in fz.files
            else np.flatnonzero(fine)[ok]
        )
        if "is_virtual" in fz.files:
            is_virt = np.asarray(fz["is_virtual"], dtype=bool)
        log(f"reused {len(pts)} fine seeds from {cfg.reuse_fines}")
    elif cfg.virtual_cells and (not cfg.resume_ckpt):
        pts_f, tgt_f, rad_f = (pts_all[fine].copy(), tgt_all[fine], diam[fine] / 2.0)
        virt = ~is_real
        tgt_v = np.asarray(tgt_all[virt], dtype=float)
        omega_free = _omega_free_budget(cfg.box, obs)
        _demand_f: float | None = None
        _demand_vec = None
        if (
            str(cfg.room_paste_floor) == "slack"
            and str(cfg.room_coating) != "off"
            and (cfg.film_field_wc is not None)
        ):
            _demand_vec = _fine_film_demand_vector(
                table, ids, vol_row, real_idx, fine, diam, cfg
            )
            _demand_f = float(_demand_vec.sum())
        if _demand_vec is not None and str(cfg.film_alloc) != "flat":
            _tgt_f_ckpt = float(tgt_f.sum())
            tgt_f, _scale_f = _film_consistent_seed_targets(tgt_f, _demand_f)
            log(
                f"  seeding ledger (single-film-field): film_alloc={cfg.film_alloc}(beta={float(getattr(cfg, 'film_alloc_beta', float('nan'))):g}, n={float(getattr(cfg, 'film_alloc_n', 2.0)):g}, t_max={getattr(cfg, 'film_alloc_t_max_um', None)}) ⇒ fine seed targets rescaled {_scale_f:.6f}× onto the active film demand (checkpoint {_tgt_f_ckpt:.2f} → {float(tgt_f.sum()):.2f} mm³); mortar reserve = |Omega'| − demand ⇒ ledger closes at {omega_free:.2f} mm³"
            )
        tgt_v, rad_v, scale_v, _v_basis = _paste_core_sizing(
            tgt_v,
            omega_free,
            demand_fine_mm3=_demand_f,
            tgt_f_table_mm3=float(tgt_f.sum()),
        )
        _seed_total = float(tgt_f.sum() + tgt_v.sum())
        if _demand_vec is not None and str(cfg.film_alloc) != "flat":
            if abs(_seed_total - omega_free) > 1e-09 * omega_free:
                raise SystemExit(
                    f"single-ledger seeding does not close: Σtgt {_seed_total:.6f} != |Ω'| {omega_free:.6f} mm³"
                )
        log(
            f"joint placement: {len(pts_f)} fine (target sum {tgt_f.sum():.2f}) + {len(tgt_v)} mortar (target sum {tgt_v.sum():.2f}, scale {scale_v:.4f}) = {tgt_f.sum() + tgt_v.sum():.2f} / |Omega'| {omega_free:.2f}"
        )
        if _demand_f is not None:
            log(
                f"  mortar cores by {_v_basis}: fine claim {_demand_f:.2f} mm3 (solid + A*t) ⇒ reserve {omega_free - _demand_f:.2f} mm3 ({100.0 * (omega_free - _demand_f) / omega_free:.2f}% of |Omega'|); seed ledger Σtgt {_seed_total:.2f} vs |Omega'| {omega_free:.2f} mm3 (Δ {_seed_total - omega_free:+.2e})"
            )
        pts_all_j = np.concatenate([pts_f, pts_all[virt]])
        rad_j = np.concatenate([rad_f, rad_v])
        tgt_j = np.concatenate([tgt_f, tgt_v])
        _vcrf = float(
            getattr(
                cfg, "virtual_core_radius_factor", VIRTUAL_CORE_RADIUS_FACTOR_DEFAULT
            )
        )
        if not 0.0 < _vcrf <= 1.0:
            raise SystemExit(
                f"--virtual-core-radius-factor must be in (0, 1], got {_vcrf:g}"
            )
        _vcrf_source = str(getattr(cfg, "virtual_core_radius_factor_source", "default"))
        rad_ov_j = np.concatenate([rad_f, _vcrf * rad_v])
        _hard_full = float((4.0 / 3.0 * np.pi * rad_j**3).sum()) / float(omega_free)
        _hard_soft = float((4.0 / 3.0 * np.pi * rad_ov_j**3).sum()) / float(omega_free)
        cfg.report_extra["virtual_core"] = {
            "radius_factor": _vcrf,
            "radius_factor_source": _vcrf_source,
            "default_radius_factor": VIRTUAL_CORE_RADIUS_FACTOR_DEFAULT,
            "placement_hard_core_fraction_full": _hard_full,
            "placement_hard_core_fraction_scaled": _hard_soft,
            "note": "particle-particle placement footprint only; solve radii/targets unchanged",
        }
        if _vcrf != 1.0:
            log(
                f"virtual-core placement footprint: {_vcrf:g}x cell radius (source {_vcrf_source}; particle-particle test only; solve radii/targets unchanged) -- joint hard-core {100 * _hard_full:.1f}% -> {100 * _hard_soft:.1f}% of |Omega'|"
            )
        else:
            log(
                "virtual-core placement footprint: 1x cell radius (explicit hard-core reproduction mode; solve radii/targets unchanged)"
            )
        res = place_fines_in_free_domain(
            pts_all_j,
            rad_j,
            obs,
            box=cfg.box,
            film=cfg.film,
            seed=cfg.seed,
            fixed=None,
            batch=1024,
            tries=24,
            max_batches=900,
            overlap_ratio=max(1.0, float(cfg.place_overlap)),
            overlap_radii=rad_ov_j,
            local_sigma=cfg.place_sigma,
            sigma_growth=0.0,
            verbose=False,
        )
        pts_j, ok = (
            res["points"],
            ~body_violations(res["points"], rad_j, obs, cfg.film),
        )
        _tm = res.get("timing") or {}
        _split = (
            f", {res.get('n_cand', 0)} candidates, film {_tm.get('film', 0.0):.0f}s/overlap {_tm.get('overlap', 0.0):.0f}s/accept {_tm.get('accept', 0.0):.0f}s"
            if _tm
            else ""
        )
        log(
            f"joint big-first: placed {int(ok.sum())}/{len(ok)} ({res['n_batch']} batches, {res['wall_s']:.0f}s{_split}"
            + (", tail handed to the fallback" if res.get("stopped_early") else "")
            + ")"
        )
        if not ok.all():
            res = place_fines_in_free_domain(
                pts_j,
                rad_j,
                obs,
                box=cfg.box,
                film=cfg.film,
                seed=cfg.seed + 1,
                fixed=ok,
                batch=64,
                tries=2000,
                max_batches=600,
                overlap_ratio=float(
                    getattr(cfg, "fallback_overlap_ratio", _FALLBACK_OVERLAP_RATIO)
                ),
                overlap_radii=rad_ov_j,
                local_sigma=cfg.place_sigma * 2.0,
                sigma_growth=0.0,
                verbose=False,
            )
            pts_j = res["points"]
            ok = ~body_violations(pts_j, rad_j, obs, cfg.film)
            log(
                f"film-only fallback: placed {int(ok.sum())}/{len(ok)} ({res['n_batch']} batches, {res['wall_s']:.0f}s, site gap >= {float(getattr(cfg, 'fallback_overlap_ratio', _FALLBACK_OVERLAP_RATIO)):g}*(r_i+r_j); virtual cores at {_vcrf:g}x radius)"
            )
        if not ok.all():
            raise SystemExit(f"{int((~ok).sum())} seeds still violate the body film")
        pts, rad, tgt = (pts_j, rad_j, tgt_j)
        n_f = len(pts_f)
        is_virt = np.concatenate(
            [np.zeros(n_f, dtype=bool), np.ones(len(tgt_v), dtype=bool)]
        )
        fine_ids = np.concatenate(
            [np.flatnonzero(fine), np.full(len(tgt_v), -1, dtype=np.int64)]
        )
        np.savez(
            out / "fine_seeds.npz",
            points=pts,
            radii=rad,
            targets=tgt,
            ok=ok,
            fine_ids=fine_ids,
            is_virtual=is_virt,
        )
    elif cfg.resume_ckpt:
        cz = np.load(cfg.resume_ckpt)
        pts, rad, tgt = (cz["points"], cz["radii"], cz["target"])
        fine_ids = (
            np.asarray(cz["fine_ids"], dtype=np.int64)
            if "fine_ids" in cz.files
            else np.empty(0, dtype=np.int64)
        )
        if "is_virtual" in cz.files:
            is_virt = np.asarray(cz["is_virtual"], dtype=bool)
            if len(is_virt) != len(pts):
                raise SystemExit(
                    f"{cfg.resume_ckpt}: is_virtual has {len(is_virt)} entries for {len(pts)} cells"
                )
        elif fine_ids.size == len(pts) and np.any(fine_ids < 0):
            is_virt = np.asarray(fine_ids < 0, dtype=bool)
            log(
                f"resume: this checkpoint predates is_virtual -- recovered the {int(is_virt.sum())} mortar cells from fine_id < 0 (exact for this pipeline: the placement branch writes -1 for exactly those slots)"
            )
        else:
            is_virt = np.zeros(len(pts), dtype=bool)
            log(
                "resume: no is_virtual and no fine_id < 0 marker -- every cell is treated as an aggregate particle (n_virtual will read 0)"
            )
        w0_prev = cz["weights"]
        ratio = cz["free_volume"] / np.maximum(tgt, 1e-30)
        keep = ratio > float(cfg.resume_prune)
        n_drop = int((~keep).sum())
        log(
            f"resume: dropping {n_drop} cells with free/target <= {cfg.resume_prune:g} (min {ratio.min():.3g})"
        )
        pts, rad, tgt = (pts[keep], rad[keep], tgt[keep])
        w0_prev = w0_prev[keep]
        if fine_ids.size == len(keep):
            fine_ids = fine_ids[keep]
        ok = np.ones(len(pts), dtype=bool)
        np.savez(
            out / "fine_seeds.npz",
            points=pts,
            radii=rad,
            targets=tgt,
            ok=ok,
            fine_ids=fine_ids,
        )
    else:
        pts0, tgt0, rad0 = (pts_all[fine].copy(), tgt_all[fine], diam[fine] / 2.0)
        rep = repair_fines(pts0, rad0, obs, box=cfg.box, film=cfg.film, seed=cfg.seed)
        ok = rep["ok"]
        fine_ids = np.flatnonzero(fine)[ok]
        pts, rad, tgt = (rep["points"][ok], rad0[ok], tgt0[ok])
        np.savez(
            out / "fine_seeds.npz",
            points=pts,
            radii=rad,
            targets=tgt,
            ok=ok,
            fine_ids=fine_ids,
        )
    if str(getattr(cfg, "seed_anisotropy", "off")) != "off":
        from laguerre_core.free_domain._seed_anisotropy import apply_seed_anisotropy

        anisotropy_started = time.perf_counter()
        elo = np.ones(len(pts), dtype=float)
        fla = np.ones(len(pts), dtype=float)
        e_gain = np.full(
            len(pts),
            float(getattr(cfg, "seed_anisotropy_elongation_gain", 1.0)),
            dtype=float,
        )
        f_gain = np.full(
            len(pts),
            float(getattr(cfg, "seed_anisotropy_flatness_gain", 1.0)),
            dtype=float,
        )
        row_for_slot = np.full(len(pts_all), -1, dtype=np.int64)
        row_for_slot[real_idx] = np.arange(len(real_idx))
        valid = (fine_ids >= 0) & (fine_ids < len(row_for_slot))
        valid[valid] &= row_for_slot[fine_ids[valid]] >= 0
        if np.any(valid):
            target_rows = table.iloc[row_for_slot[fine_ids[valid]]]
            elo[valid] = target_rows["Geometry_Elongation"].to_numpy(float)
            fla[valid] = target_rows["Geometry_Flatness"].to_numpy(float)
            if str(getattr(cfg, "seed_anisotropy_profile", "uniform")) == "mid_size":
                d_key = (
                    "W_sieve" if "W_sieve" in target_rows.columns else "target_diameter"
                )
                d = target_rows[d_key].to_numpy(float)
                e_profile = np.interp(
                    d, [0.15, 0.3, 0.6, 1.18, 2.36], [0.0, 0.0, 0.5, 0.75, 0.75]
                )
                f_profile = np.interp(
                    d, [0.15, 0.3, 0.6, 1.18, 2.36], [0.0, 0.0, 0.25, 0.5, 0.5]
                )
                e_gain[valid] *= e_profile
                f_gain[valid] *= f_profile
        selected = valid & ~(
            is_virt if len(is_virt) == len(pts) else np.zeros(len(pts), dtype=bool)
        )
        before = pts.copy()
        candidate, arep = apply_seed_anisotropy(
            before,
            selected=selected,
            elongation=elo,
            flatness=fla,
            strength=float(getattr(cfg, "seed_anisotropy_strength", 0.25)),
            elongation_gain=e_gain,
            flatness_gain=f_gain,
            max_shift_fraction=float(getattr(cfg, "seed_anisotropy_max_shift", 0.1)),
            k_neighbors=int(getattr(cfg, "seed_anisotropy_neighbors", 8)),
            axis=str(getattr(cfg, "seed_anisotropy_axis", "z")),
            domain_limits=np.array([[0.0, float(cfg.box)]] * 3),
        )
        delta = candidate - before
        scales = np.ones(len(pts))
        pts = candidate.copy()
        for fac in (0.5, 0.25, 0.125, 0.0):
            bad = body_violations(pts, rad, obs, cfg.film)
            if not np.any(bad):
                break
            scales[bad] = fac
            pts[bad] = before[bad] + fac * delta[bad]
        if np.any(body_violations(pts, rad, obs, cfg.film)):
            raise RuntimeError(
                "Seed anisotropy input violates the coarse-body clearance"
            )
        from scipy.spatial import cKDTree

        for _ in range(2):
            near = cKDTree(pts).query_pairs(0.0001, output_type="ndarray")
            if not len(near):
                break
            revert = np.unique(near)
            pts[revert], scales[revert] = (before[revert], 0.0)
        if len(cKDTree(pts).query_pairs(0.0001, output_type="ndarray")):
            pts, scales = (before, np.zeros(len(pts)))
        changed = np.linalg.norm(delta, axis=1) > 0.0
        accepted_scale = float(scales[changed].mean()) if changed.any() else 0.0
        rec = arep.as_dict()
        rec["profile"] = str(getattr(cfg, "seed_anisotropy_profile", "uniform"))
        rec["accepted_scale"] = float(accepted_scale)
        rec["accepted_scale_definition"] = (
            "Mean accepted displacement fraction among proposed moving sites"
        )
        rec["backtrack_kind"] = "per_site"
        rec["n_reverted_sites"] = int(np.count_nonzero(changed & (scales == 0)))
        rec["effective_max_shift_mm"] = float(
            np.linalg.norm(pts - before, axis=1).max(initial=0.0)
        )
        rec["effective_rms_shift_mm"] = float(
            np.sqrt(np.mean(np.sum((pts - before) ** 2, axis=1)))
        )
        rec["effective_moved"] = int(
            np.count_nonzero(np.linalg.norm(pts - before, axis=1))
        )
        rec["wall_s"] = time.perf_counter() - anisotropy_started
        rec["film_gate_mm"] = float(cfg.film)
        cfg.report_extra["seed_anisotropy"] = rec
        log(
            f"seed anisotropy: mode={cfg.seed_anisotropy} selected={arep.selected} accepted_scale={accepted_scale:g} max shift={rec['effective_max_shift_mm']:.4g} mm (strength={arep.strength:g}, axis={arep.axis}, k={arep.k_neighbors})"
        )
    else:
        cfg.report_extra["seed_anisotropy"] = {
            "enabled": False,
            "mode": "off",
            "reason": "Final-body benefit and solve cost have not yet passed the full A/B gate.",
        }
        log("seed anisotropy: mode=off (resolved CLI/default; full A/B gate pending)")
    from scipy.spatial import cKDTree

    order = cKDTree(pts).query_pairs(0.0001, output_type="ndarray")
    drop = np.unique(order[:, 1]) if len(order) else np.empty(0, dtype=np.int64)
    if len(drop):
        keep = np.ones(len(pts), dtype=bool)
        keep[drop] = False
        log(f"dropped {len(drop)} coincident fine seeds")
        pts, rad, tgt = (pts[keep], rad[keep], tgt[keep])
        fine_ids = fine_ids[keep]
        if is_virt.size:
            is_virt = is_virt[keep]
    if str(getattr(cfg, "seed_anisotropy", "off")) != "off":
        np.savez(
            out / "fine_seeds.npz",
            points=pts,
            radii=rad,
            targets=tgt,
            ok=np.ones(len(pts), dtype=bool),
            fine_ids=fine_ids,
            is_virtual=is_virt if is_virt.size else np.zeros(len(pts), dtype=bool),
        )
    dom = free_domain_spec(
        {"type": "box", "limits": np.array([[0.0, cfg.box]] * 3)}, obs
    )
    if cfg.resume_ckpt:
        scale = 1.0
        tgt = tgt * (dom["volume"] / tgt.sum())
        log(
            f"fine {len(pts)}  target sum {tgt.sum():.4f}  |Omega'| {dom['volume']:.4f}"
        )
    elif is_virt.size:
        scale = 1.0
        log(
            f"seeds {len(pts)} ({int(is_virt.sum())} mortar)  target sum {tgt.sum():.4f}  |Omega'| {dom['volume']:.4f}  scale 1.0 (closed by the mortar)"
        )
    else:
        scale = free_domain_target_scale(
            tgt, None, obs, cfg.box**3, box_domain_limits(dom)
        )
        tgt = tgt * scale
        log(
            f"fine {len(pts)}  target sum {tgt.sum():.4f}  |Omega'| {dom['volume']:.4f}  scale {scale:.4f}"
        )
    _film_info = cfg.report_extra.get("film_field")
    if _film_info:
        _coarse_v = float(obs.volume.sum())
        _omega = float(dom["volume"])
        _film_info = dict(_film_info)
        _excl = cfg.report_extra.get("film_exclusion") or {}
        _r0_shell = float(_film_info.get("reserved_shell_mm3", 0.0))
        _bound_v = float(obs_tex.volume.sum())
        _film_info["stage2_account"] = {
            "box_mm3": float(cfg.box) ** 3,
            "coarse_cells_mm3": _coarse_v,
            "coarse_fraction": _coarse_v / float(cfg.box) ** 3,
            "coarse_bound_mm3": _bound_v,
            "exclude_shell_reserved_mm3": max(_bound_v - _coarse_v, 0.0),
            "released_shell_mm3": max(_bound_v - _coarse_v, 0.0),
            "released_frac_of_r0_shell": max(_bound_v - _coarse_v, 0.0) / _r0_shell
            if _r0_shell > 0
            else None,
            "exclude_mesh": _excl.get("exclude_mesh", ""),
            "exclude_retain_f": _excl.get("retain_f"),
            "omega_prime_mm3": _omega,
            "omega_prime_fraction": _omega / float(cfg.box) ** 3,
            "fine_target_sum_mm3": float(tgt.sum()),
            "fine_rescale_from_table": float(scale),
            "shell_reserved_mm3": float(_film_info.get("reserved_shell_mm3", 0.0)),
            "shell_share_of_omega_prime": float(
                _film_info.get("reserved_shell_mm3", 0.0)
            )
            / _omega
            if _omega > 0
            else None,
        }
        cfg.report_extra["film_field"] = _film_info
        log(
            f"film account: coarse {_coarse_v:.2f} mm3 ({100 * _coarse_v / float(cfg.box) ** 3:.2f} %), |Omega'| {_omega:.2f}, fine targets {tgt.sum():.2f} (rescale {scale:.6f}), shells {_film_info['stage2_account']['shell_reserved_mm3']:.2f} mm3 = {100 * _film_info['stage2_account']['shell_share_of_omega_prime']:.3f} % of Omega'"
        )
    return SeedGeometry(
        pts=pts,
        rad=rad,
        tgt=tgt,
        fine_ids=fine_ids,
        is_virt=is_virt,
        diam=diam,
        dom=dom,
        obs=obs,
        obs_tex=obs_tex,
        placed=placed,
        n_drop=n_drop,
        scale=scale,
        w0_prev=w0_prev,
    )
