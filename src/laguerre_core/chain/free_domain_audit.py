from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = PACKAGE_ROOT
sys.path.insert(0, str(REPO))
import laguerre_core.chain._film_gate as _film_gate
import laguerre_core.chain._fine_artifact as _fa
from laguerre_core.free_domain import ObstacleSet, point_ellipsoid_distance_batched
from laguerre_core.free_domain._clip import FreeCells, body_volume_in_domain, clip_cells
from laguerre_core.geometry.morphology_metrics import compute_morphology_metrics
from laguerre_core.orchestration._metrics_summary import compute_pdf_error

COARSE_D = 2.36
BIN_EDGES = (0.3, 0.6, 1.18, 2.36, 4.75)
GAP_THRESHOLDS = (0.005, 0.0105, 0.02, 0.05, 0.1)


def ellipsoid_surface_area(semi: np.ndarray) -> np.ndarray:
    a = np.asarray(semi, dtype=float)
    p = 1.6075
    ap, bp, cp = (a[:, 0] ** p, a[:, 1] ** p, a[:, 2] ** p)
    return 4.0 * np.pi * ((ap * bp + ap * cp + bp * cp) / 3.0) ** (1.0 / p)


def ellipsoid_sphericity(semi: np.ndarray) -> np.ndarray:
    a = np.asarray(semi, dtype=float)
    vol = 4.0 / 3.0 * np.pi * np.prod(a, axis=1)
    r_eq = (3.0 * vol / (4.0 * np.pi)) ** (1.0 / 3.0)
    return 4.0 * np.pi * r_eq**2 / ellipsoid_surface_area(a)


def _stats(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return {}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p10": float(np.percentile(x, 10)),
        "p90": float(np.percentile(x, 90)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def _film_gate_comparisons(gate_mm: float, bb_min: float, fb: np.ndarray) -> dict:
    fb = np.asarray(fb, dtype=float)
    fin = fb[np.isfinite(fb)]
    return {
        "body_body_min_gap_ok": bool(float(bb_min) >= gate_mm - 1e-09),
        "fine_body_min_gap_ok": bool(
            fin.size == 0 or float(fin.min()) >= gate_mm - 1e-09
        ),
        "fine_body_violations": int((fb < gate_mm - 1e-09).sum()),
    }


def _load_run_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "obstacle_laguerre_run", REPO / "chain" / "free_domain_run.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["obstacle_laguerre_run"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rebuild_placement(
    table,
    ids,
    fine_slots,
    pts_all,
    diam_all,
    inflate: float,
    film: float,
    box: float,
    seed: int,
    obstacle_inflate: float = 1.1,
    obstacle_shape: str = "hull",
    hull_vertices: int = 60,
    hull_placement: str = "direct",
    hull_n_dirs: int = 162,
):
    mod = _load_run_mod()
    placed = mod.place_bodies(
        table,
        ids,
        inflate=inflate,
        film=film,
        box=box,
        seed=seed,
        obstacle_inflate=obstacle_inflate,
        obstacle_shape=obstacle_shape,
        hull_vertices=hull_vertices,
        hull_placement=hull_placement,
        hull_n_dirs=hull_n_dirs,
    )
    pts0 = np.asarray(pts_all, dtype=float)[fine_slots].copy()
    rad0 = np.asarray(diam_all, dtype=float)[fine_slots] / 2.0
    rep = mod.repair_fines(
        pts0, rad0, placed.obs, box=box, film=film, seed=seed, verbose=False
    )
    return (rep["points"], rep["ok"], placed.obs, placed.bare_semi)


BARE_AGGREGATE_FORM_TOL = 0.1


def _bare_aggregate_fidelity(
    delivered: dict,
    table_target: dict,
    *,
    placed_proxy: dict | None = None,
    tol: float = BARE_AGGREGATE_FORM_TOL,
    caliber: str = "",
) -> dict:
    axes = ("sphericity", "elongation", "flatness")
    ach = {k: np.asarray(delivered[k], float) for k in axes}
    tgt = {k: np.asarray(table_target[k], float) for k in axes}
    n = len(ach["sphericity"])
    if any((len(ach[k]) != n for k in axes)) or any((len(tgt[k]) != n for k in axes)):
        return {
            "n": n,
            "error": "delivered/target length mismatch",
            "gate": {"tol": tol, "passed": False},
        }
    out_axes: dict = {}
    failed: list[str] = []
    for k in axes:
        e = np.abs(ach[k] / np.maximum(tgt[k], 1e-30) - 1.0)
        blk = {
            "n": int(e.size),
            "target_mean": float(tgt[k].mean()),
            "delivered_mean": float(ach[k].mean()),
            "err_mean": float(e.mean()),
            "err_p50": float(np.median(e)),
            "err_p95": float(np.percentile(e, 95)) if e.size else float("nan"),
            "err_max": float(e.max()) if e.size else float("nan"),
        }
        if placed_proxy is not None and k in placed_proxy:
            p = np.asarray(placed_proxy[k], float)
            if len(p) == n:
                ep = np.abs(p / np.maximum(tgt[k], 1e-30) - 1.0)
                blk["placed_proxy_mean"] = float(p.mean())
                blk["placed_proxy_err_mean"] = float(ep.mean())
        out_axes[k] = blk
        if blk["err_mean"] > float(tol):
            failed.append(k)
    return {
        "n": int(n),
        "axes": out_axes,
        "gate": {
            "tol": float(tol),
            "passed": bool(not failed),
            "failed_axes": failed,
            "basis": "delivered bare-aggregate surface ψ/E/F vs the SAMPLING TABLE, per particle (start = table, end = delivered surface); the wrap/convex-hull column is informational and belongs to the obstacle class (see _hull_sphericity_block)",
            "caliber": caliber
            or "radial_field (carve diagnostics: fan_vol_area on the delivered mesh's inscribed radial resampling)",
        },
    }


def _hull_sphericity_block(centroids, r_vals, ico_v, mesh=None) -> dict:
    from scipy.spatial import ConvexHull
    from laguerre_core.free_domain._shape_library import facet_share

    psi, share = ([], [])
    for i in range(len(centroids)):
        if mesh is not None:
            v0, v1 = (int(mesh["vptr"][i]), int(mesh["vptr"][i + 1]))
            f0, f1 = (int(mesh["fptr"][i]), int(mesh["fptr"][i + 1]))
            pts = np.asarray(mesh["verts"][v0:v1], float)
            faces_i = np.asarray(mesh["faces"][f0:f1], np.int64) - v0
        else:
            pts = centroids[i] + r_vals[i][:, None] * ico_v
            faces_i = None
        try:
            hull = ConvexHull(pts)
        except Exception:
            continue
        if faces_i is not None:
            psi.append((36.0 * np.pi * hull.volume**2) ** (1 / 3) / hull.area)
            share.append(facet_share(np.asarray(pts, float), faces_i))
            continue
        psi.append((36.0 * np.pi * hull.volume**2) ** (1 / 3) / hull.area)
        share.append(
            facet_share(
                np.asarray(hull.points), np.asarray(hull.simplices, dtype=np.int64)
            )
        )
    if not len(psi):
        return {}
    psi = np.asarray(psi)
    share = np.asarray(share)
    gate = {"facet_share_median_min": 0.03, "hull_psi_median_max": 0.89}
    return {
        "n": int(len(psi)),
        "mean": float(psi.mean()),
        "p10": float(np.percentile(psi, 10)),
        "p90": float(np.percentile(psi, 90)),
        "min": float(psi.min()),
        "max": float(psi.max()),
        "facet_share_median": float(np.median(share)),
        "facet_share_p05": float(np.percentile(share, 5)),
        "facet_share_min": float(share.min()),
        "angularity_gate": {
            **gate,
            "passed": bool(
                float(np.median(share)) >= gate["facet_share_median_min"]
                and float(np.median(psi)) <= gate["hull_psi_median_max"]
            ),
            "role": "informational",
            "deprecated_decision": True,
        },
        "gate_v2": {
            "role": "informational",
            "facet_share": {
                "value_median": float(np.median(share)),
                "value_p05": float(np.percentile(share, 5)),
                "demoted_reason": "resolution quantity: the same SH-25 face reads 0.0004 at 19800 faces, 0.0048 at 1280 faces and 0.0513 at the 30-64 vertex KMeans hull — demanding >=0.030 only forces a low-polygon convex delivery, which contradicts the concavity gate",
            },
            "hull_psi": {
                "value_median": float(np.median(psi)),
                "demoted_reason": "the reference band (0.860) is the WRAP/hull class (order-25 LS-coarse hulls, solidity == 1), not bare aggregate; it stays useful as a faceted-vs-rough-ellipsoid diagnostic only",
            },
            "decision_authority": "coarse_bare_aggregate_fidelity.gate (delivered bare-aggregate surface ψ/E/F vs the sampling table)",
        },
        "note": "informational only: hull psi vs the WRAP/hull class (library LS-coarse median 0.860, solidity == 1) and facet share - both belong to the obstacle class, not to the bare aggregate. The bare-aggregate gate is coarse_bare_aggregate_fidelity (surface psi/E/F vs the sampling table, per particle).",
    }


def _ico_faces(n_dirs: int):
    from laguerre_core.free_domain._carve import icosphere

    for s in range(7):
        if 10 * 4**s + 2 == int(n_dirs):
            return icosphere(s)[1]
    raise ValueError(f"direction count {n_dirs} is not an icosphere mesh")


from laguerre_core.final_surface import load_delivered_coarse

RADIAL_FAN_HULL_TOL = 0.01
MTD_TARGET_HIT_MIN = 0.8


def _concavity_stats(
    n,
    deg,
    ok,
    solidity,
    mtd_rel,
    targets,
    solidity_hull_max,
    target_hit_min,
    *,
    basis,
    hull_like_tol=1e-09,
    reading_source: str = "",
) -> dict:
    sol_ok = solidity[ok]
    hull_like = (
        float((sol_ok > 1.0 - float(hull_like_tol)).mean())
        if len(sol_ok)
        else float("nan")
    )
    out = {
        "n": int(n),
        "n_degenerate_sphere": int(np.asarray(deg, bool).sum()),
        "n_scored": int(ok.sum()),
        "solidity": {
            "p10": float(np.percentile(sol_ok, 10)) if len(sol_ok) else None,
            "median": float(np.median(sol_ok)) if len(sol_ok) else None,
            "p90": float(np.percentile(sol_ok, 90)) if len(sol_ok) else None,
        },
        "hull_like_fraction": hull_like,
        "gate": {
            "solidity_hull_max": float(solidity_hull_max),
            "hull_like_tol": float(hull_like_tol),
            "hull_like_fraction": hull_like,
            "passed": bool(not len(sol_ok) or hull_like <= float(solidity_hull_max)),
        },
        "basis": basis,
        "reading_source": reading_source or "delivered_mesh",
    }
    if not len(sol_ok):
        out["gate"]["note"] = (
            "no scorable bodies (all degenerate placeholders) — gate not evaluable"
        )
    mr = mtd_rel[ok]
    out["mtd_over_r_eq"] = {
        "p10": float(np.percentile(mr, 10)) if len(mr) else None,
        "median": float(np.median(mr)) if len(mr) else None,
        "p90": float(np.percentile(mr, 90)) if len(mr) else None,
    }
    if targets is not None and ok.any():
        tg = np.asarray(targets, float)[ok]
        good = tg > 1e-12
        if good.any():
            hit = float(np.median(mtd_rel[ok][good] / tg[good]))
            out["target_hit_median"] = hit
            if target_hit_min is not None:
                out["gate"]["target_hit_min"] = float(target_hit_min)
                out["gate"]["target_hit_median"] = hit
                out["gate"]["passed"] = bool(
                    out["gate"]["passed"] and hit >= float(target_hit_min)
                )
    return out


def _run_texture_target(carve_dir) -> str:
    import json
    from pathlib import Path

    try:
        d = json.loads(
            (Path(carve_dir) / "fine_delivery_report.json").read_text(encoding="utf-8")
        )
    except Exception:
        return ""
    return str(d.get("texture_target") or "")


def _concavity_block(
    radii,
    dirs,
    faces,
    *,
    mesh=None,
    r_eq=None,
    targets=None,
    solidity_hull_max: float = 0.05,
    target_hit_min: float | None = None,
    native_meshes: dict | None = None,
) -> dict:
    from scipy.spatial import ConvexHull

    if mesh is not None:
        n = len(mesh["vptr"]) - 1
        vol = np.zeros(n)
        vh = np.zeros(n)
        ah = np.zeros(n)
        dg = np.zeros(n, dtype=bool)
        for i in range(n):
            v0, v1 = (int(mesh["vptr"][i]), int(mesh["vptr"][i + 1]))
            f0, f1 = (int(mesh["fptr"][i]), int(mesh["fptr"][i + 1]))
            pts = np.asarray(mesh["verts"][v0:v1], float)
            tri = np.asarray(mesh["faces"][f0:f1], np.int64) - v0
            if len(pts) < 4 or not len(tri):
                dg[i] = True
                continue
            vol[i] = abs(
                float(
                    np.einsum(
                        "fc,fc->",
                        pts[tri[:, 0]],
                        np.cross(
                            pts[tri[:, 1]] - pts[tri[:, 0]],
                            pts[tri[:, 2]] - pts[tri[:, 0]],
                        ),
                    )
                )
                / 6.0
            )
            try:
                h = ConvexHull(pts)
            except Exception:
                dg[i] = True
                continue
            vh[i] = h.volume
            ah[i] = h.area
        ok = ~dg & (ah > 0) & (vol > 0)
        sol = np.where(ok, vol / np.maximum(vh, 1e-30), 1.0)
        rr = (3.0 * np.maximum(vol, 1e-30) / (4.0 * np.pi)) ** (1.0 / 3.0)
        mtd_rel = np.where(
            ok, (vh - vol) / np.maximum(ah, 1e-30) / np.maximum(rr, 1e-30), 0.0
        )
        return _concavity_stats(
            n,
            dg,
            ok,
            sol,
            mtd_rel,
            targets,
            solidity_hull_max,
            target_hit_min,
            basis="solidity = V_mesh/V_hull on the DELIVERED MESH (literature convexity CI); a convex hull scores exactly 1.0 and MTD/r_eq exactly 0 — the only channel that can see a convex-hull delivery (angularity_gate cannot)",
            hull_like_tol=1e-09,
            reading_source="delivered_mesh",
        )
    from laguerre_core.free_domain._carve import fan_vol_area

    r = np.asarray(radii, dtype=float)
    if r.ndim != 2 or r.shape[1] != len(dirs):
        return {"available": False, "error": f"radii {r.shape} vs dirs {len(dirs)}"}
    d = np.asarray(dirs, float)
    fc = np.asarray(faces, np.int64)
    n = len(r)
    dg = r.max(axis=1) - r.min(axis=1) < 1e-09
    vh = np.zeros(n)
    ah = np.zeros(n)
    vol = np.zeros(n)
    _chunk = 2048
    for s0 in range(0, n, _chunk):
        s1 = min(s0 + _chunk, n)
        v_sub, _a_sub = fan_vol_area(d, fc, r[s0:s1].T)
        vol[s0:s1] = v_sub
    for i in range(n):
        if dg[i]:
            continue
        try:
            h = ConvexHull(r[i][:, None] * d)
        except Exception:
            dg[i] = True
            continue
        vh[i] = h.volume
        ah[i] = h.area
    for i, (vertices, triangles) in (native_meshes or {}).items():
        from laguerre_core.free_domain._native_fallback import mesh_measure

        h = ConvexHull(vertices)
        vol[i] = mesh_measure(vertices, triangles)[0]
        vh[i], ah[i], dg[i] = (h.volume, h.area, False)
    ok = ~dg & (ah > 0)
    sol = np.where(ok, vol / np.maximum(vh, 1e-30), 1.0)
    rr = (
        (3.0 * np.maximum(vol, 1e-30) / (4.0 * np.pi)) ** (1.0 / 3.0)
        if r_eq is None
        else np.asarray(r_eq, float)
    )
    mtd_rel = np.where(
        ok, (vh - vol) / np.maximum(ah, 1e-30) / np.maximum(rr, 1e-30), 0.0
    )
    return _concavity_stats(
        n,
        dg,
        ok,
        sol,
        mtd_rel,
        targets,
        solidity_hull_max,
        target_hit_min,
        basis="solidity = V_mesh/V_hull (literature convexity CI) on the delivered radial field; a convex body scores 1 - fan deficit (0.81% at 642 dirs) and MTD/r_eq 0",
        hull_like_tol=RADIAL_FAN_HULL_TOL,
        reading_source="mixed_boundary_mesh" if native_meshes else "radial_grid",
    )


SPIKINESS_REAL_P99 = 0.0369


def _spikiness_block(
    radii,
    dirs,
    faces,
    *,
    nbrs=None,
    p50_ratio_max: float = 1.5,
    p95_ratio_max: float = 2.5,
) -> dict:
    from laguerre_core.free_domain._spikiness import radial_spikiness

    r = np.asarray(radii, float)
    if r.ndim == 1:
        r = r[None, :]
    const = r.max(axis=1) - r.min(axis=1) <= 1e-09
    score = radial_spikiness(r, faces, nbrs)
    ok = np.isfinite(score) & ~const
    s = np.asarray(score[ok], float) if ok.any() else np.zeros(0)
    if not len(s):
        return {
            "n": int(len(r)),
            "n_degenerate_const": int(const.sum()),
            "n_scored": 0,
            "spikiness": {},
            "ratio_to_real_p99": {},
            "gate": {
                "passed": True,
                "note": "no valid entries (all are constant-radius placeholders)",
            },
        }
    q = {
        "p50": float(np.median(s)),
        "p95": float(np.quantile(s, 0.95)),
        "p100": float(s.max()),
    }
    ratio = {k: v / SPIKINESS_REAL_P99 for k, v in q.items()}
    passed = bool(ratio["p50"] <= p50_ratio_max and ratio["p95"] <= p95_ratio_max)
    return {
        "n": int(len(r)),
        "n_degenerate_const": int(const.sum()),
        "n_scored": int(len(s)),
        "spikiness": q,
        "ratio_to_real_p99": ratio,
        "gate": {
            "passed": passed,
            "basis": f"spikiness / real-aggregate p99 ({SPIKINESS_REAL_P99:.4f}); gate p50 <= {p50_ratio_max}x and p95 <= {p95_ratio_max}x",
            "note": "a hull's spikiness is ~0, so read this gate together with `_concavity_block`; the two bracket the acceptable band",
        },
    }


def _coarse_spikiness(mesh) -> dict:
    from laguerre_core.free_domain._carve import icosphere

    if mesh is None:
        return {
            "available": False,
            "error": "no enhanced_packing_carve.npz export — the gate reads the EXPORTED body, not the texture-stage surface_* (see load_delivered_coarse)",
        }
    from laguerre_core.free_domain._surface_spectrum import radial_from_mesh

    dirs, faces = icosphere(3)
    n = len(mesh["vptr"]) - 1
    out = np.zeros((n, len(dirs)))
    keep = np.zeros(n, bool)
    for i in range(n):
        v0, v1 = (int(mesh["vptr"][i]), int(mesh["vptr"][i + 1]))
        f0, f1 = (int(mesh["fptr"][i]), int(mesh["fptr"][i + 1]))
        if v1 - v0 < 4 or f1 - f0 < 4:
            continue
        pts = np.asarray(mesh["verts"][v0:v1], float)
        tri = np.asarray(mesh["faces"][f0:f1], np.int64) - v0
        c = pts.mean(axis=0)
        try:
            r = np.asarray(
                radial_from_mesh(dirs, pts - c, tri, origin=np.zeros(3)), float
            )
        except Exception:
            continue
        if np.all(np.isfinite(r)) and r.min() > 0:
            out[i] = r
            keep[i] = True
    blk = _spikiness_block(out[keep], dirs, faces) if keep.any() else {"n_scored": 0}
    blk["n_bodies"] = int(n)
    blk["basis"] = (
        "DELIVERED coarse export (enhanced_packing_carve.npz), radial field re-cast per body; complements coarse_final_concavity — a convex hull scores ~0 here and 1.0 solidity there"
    )
    return blk


def _load_lineage(artifact: Path, z) -> dict | None:
    art = Path(artifact)
    csv_path = art / "csv" / f"{art.name}_per_particle.csv"
    if not csv_path.exists():
        return None
    info: dict = {"csv": str(csv_path)}
    try:
        frame = pd.read_csv(csv_path)
    except (OSError, ValueError) as exc:
        return {"csv": str(csv_path), "ok": False, "error": str(exc)}
    info["frame"] = frame
    need = {
        "cell_index",
        "solver_cell_target_volume",
        "converged_cell_target_volume",
        "solver_cell_actual_volume",
    }
    missing = sorted(need - set(frame.columns))
    if missing:
        return info | {"ok": False, "error": f"missing columns {missing}"}
    ci = np.asarray(frame["cell_index"], dtype=np.int64)
    tgt = np.asarray(z["target"], dtype=float)
    in_range = ci.size > 0 and ci.min() >= 0 and (ci.max() < len(tgt))
    dev = (
        float(
            np.max(
                np.abs(
                    np.asarray(frame["converged_cell_target_volume"], dtype=float)
                    - tgt[ci]
                )
            )
        )
        if in_range
        else float("nan")
    )
    fv = np.asarray(z["free_volume"], dtype=float)
    dev_actual = (
        float(
            np.max(
                np.abs(
                    np.asarray(frame["solver_cell_actual_volume"], dtype=float) - fv[ci]
                )
            )
        )
        if in_range
        else float("nan")
    )
    info["result_cross_check"] = {
        "rule": "the CSV's converged_cell_target_volume / actual_volume equal result.npz target / free_volume at cell_index",
        "max_abs_dev_target": dev,
        "max_abs_dev_actual": dev_actual,
        "passed": bool(
            in_range
            and dev <= 1e-09 * max(float(np.abs(tgt).max()), 1.0)
            and (dev_actual <= 1e-09 * max(float(np.abs(fv).max()), 1.0))
        ),
    }
    j = art / "csv" / "lineage.json"
    if j.exists():
        try:
            info.update(json.loads(j.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    info["ok"] = bool(info["result_cross_check"]["passed"])
    return info


def _load_pores(out: Path) -> dict | None:
    p = Path(out) / "pores_summary.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _delivered_coarse_solid(texture_dir: Path | None) -> dict:
    out = {
        "available": False,
        "basis": None,
        "volume_mm3": None,
        "n": 0,
        "nominal_mm3": None,
        "gap_mm3": None,
    }
    if texture_dir is None:
        return out
    csvs = sorted(
        (
            p
            for pat in (
                "free_domain_diagnostics_*.csv",
                "texture_diagnostics_*.csv",
                "mollon_diagnostics_*.csv",
            )
            for p in Path(texture_dir).glob(pat)
        )
    )
    if csvs:
        try:
            import pandas as pd

            md = pd.read_csv(csvs[-1])
            if "bare_actual_volume" in md.columns:
                v = md["bare_actual_volume"].to_numpy(dtype=float)
                v = v[np.isfinite(v)]
                if v.size:
                    out.update(
                        {
                            "available": True,
                            "basis": "diagnostics_csv",
                            "volume_mm3": float(v.sum()),
                            "n": int(v.size),
                        }
                    )
                    return out
        except (OSError, ValueError):
            pass
    npzs = sorted(Path(texture_dir).glob("enhanced_packing_*.npz"))
    if not npzs:
        return out
    z = np.load(npzs[-1], allow_pickle=True)
    if "r_values" not in z.files:
        return out
    r_vals = np.asarray(z["r_values"], dtype=float)
    ico_v = np.asarray(z["icosphere_vertices"], dtype=float)
    from laguerre_core.free_domain._carve import CarveTexture

    subdiv = next((s for s in range(6) if 10 * 4**s + 2 == len(ico_v)), None)
    if subdiv is None:
        return out
    star, _ = CarveTexture(subdiv).vol_area(r_vals.T)
    vol = float(star.sum())
    basis = "radial_grid"
    if "surface_verts" in z.files:
        sv = np.asarray(z["surface_verts"], dtype=float)
        sf = np.asarray(z["surface_faces"], dtype=np.int64)
        svptr = np.asarray(z["surface_vptr"], dtype=np.int64)
        sfptr = np.asarray(z["surface_fptr"], dtype=np.int64)
        mesh = []
        for k in range(len(svptr) - 1):
            tri = sv[svptr[k] : svptr[k + 1]][sf[sfptr[k] : sfptr[k + 1]] - svptr[k]]
            a, b, c = (tri[:, 0], tri[:, 1], tri[:, 2])
            mesh.append(
                abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))
            )
        if len(mesh) == len(r_vals):
            vol, basis = (float(np.sum(mesh)), "delivered_mesh")
    out.update(
        {
            "available": True,
            "basis": basis,
            "volume_mm3": vol,
            "n": int(len(r_vals)),
            "radial_grid_mm3": float(star.sum()),
        }
    )
    return out


def interpenetration_gate(
    room: str,
    pen_max_mm: float,
    n_deeper_than_tau: int,
    lp_tol_mm: float,
    *,
    tau_mm: float = 0.0315,
    n_center_inside: int = 0,
) -> tuple[bool, str]:
    if room != "omega":
        return (True, "")
    if float(pen_max_mm) <= float(lp_tol_mm) and int(n_deeper_than_tau) == 0:
        return (True, "")
    return (
        False,
        f"audit hard gate failed: under the Ω′ room the delivered body still penetrates the coarse aggregate - max depth {float(pen_max_mm):.3e} mm (gate {float(lp_tol_mm):.0e} mm), deeper than tau={tau_mm} mm: {int(n_deeper_than_tau)} particles, {int(n_center_inside)} with the centroid inside. The placement LP certificate should not allow this; stopping the audit",
    )


def _fine_delivery(
    roots,
    fine_ids: np.ndarray,
    *,
    aspect_warn: float | None = None,
    box: float = 0.0,
    design_material_mm3: float | None = None,
    result_z=None,
    film_mm: float | None = None,
    mtd_target_by_id=None,
    bind_mtd_target: bool | None = None,
) -> tuple[_fa.FineArtifact | None, dict]:
    p = None
    for r in roots:
        p = _fa.locate(Path(r))
        if p is not None:
            break
    if p is None:
        looked = ", ".join((str(Path(r) / "carve") for r in roots))
        return (
            None,
            {
                "available": False,
                "note": f"no fine delivery artifact under {looked} (looked for {'/'.join(_fa.FINE_NPZ_NAMES)}); the fine phase is cells only — its metrics are in 'morphology'",
            },
        )
    try:
        art = _fa.load(p, fine_ids=fine_ids)
    except SystemExit as exc:
        return (None, {"available": False, "path": str(p), "guard_failed": str(exc)})
    if art.kind != "delivery":
        return (
            None,
            {
                "available": False,
                "path": str(p),
                "kind": art.kind,
                "basis": art.basis,
                "note": "this file is a *textured cell* artifact (targets = cell volume), not a delivered aggregate surface — scoring it as aggregate would inflate the aggregate fraction (55% -> 76% on F50); fine metrics stay in 'morphology'",
            },
        )
    rep = _fa.load_report(p.parent)
    s = _fa.summary(art, aspect_warn=aspect_warn)
    s["available"] = True
    s["schema"] = {
        "basis": art.basis,
        "n": int(art.n),
        "schema_version": int(art.schema_version),
        "n_total_fine": int(np.sum(np.asarray(fine_ids) >= 0)),
    }
    s["concavity"] = _concavity_block(
        art.radii,
        art.dirs,
        art.faces,
        r_eq=(3.0 * np.asarray(art.volume, float) / (4.0 * np.pi)) ** (1.0 / 3.0),
        native_meshes=art.native_meshes,
    )
    _delivered_mask = ~np.asarray(art.refused, bool)
    if _delivered_mask.any():
        _tgt = None
        _bind = bool(bind_mtd_target)
        if mtd_target_by_id is not None:
            _pids = np.asarray(art.particle_ids)[_delivered_mask]
            _tgt = np.asarray(
                mtd_target_by_id.reindex(_pids).to_numpy(dtype=float), float
            )
            if bind_mtd_target is None:
                _bind = True
        _dc = _concavity_block(
            np.asarray(art.radii, float)[_delivered_mask],
            art.dirs,
            art.faces,
            r_eq=(3.0 * np.asarray(art.volume, float)[_delivered_mask] / (4.0 * np.pi))
            ** (1.0 / 3.0),
            targets=_tgt,
            target_hit_min=MTD_TARGET_HIT_MIN if _bind and _tgt is not None else None,
            native_meshes={
                k: art.native_meshes[int(i)]
                for k, i in enumerate(np.flatnonzero(_delivered_mask))
                if int(i) in (art.native_meshes or {})
            },
        )
        _dc["basis"] = "DELIVERED subset only (refused/demoted excluded) — this is the "
        _dc["run_texture_target"] = _run_texture_target(art.path.parent)
        s["concavity_delivered"] = _dc
        radial_mask = _delivered_mask.copy()
        radial_mask[list(art.native_meshes or {})] = False
        s["spikiness_delivered"] = _spikiness_block(
            np.asarray(art.radii, float)[radial_mask], art.dirs, art.faces
        )
        s["spikiness_delivered"]["n_native_boundaries_not_radially_scored"] = len(
            art.native_meshes or {}
        )
    comp = rep.get("compensate") or {}
    if comp or rep.get("compensate_history"):
        s["compensation"] = {
            "rounds": len(comp.get("history") or rep.get("compensate_history") or []),
            "history": comp.get("history") or rep.get("compensate_history") or [],
            "selection": comp.get("selection"),
            "n_demoted": comp.get("n_demoted"),
            "n_short_add": comp.get("n_short_add"),
            "short_mode": comp.get("short_mode"),
            "budget_mm3": comp.get("budget_mm3"),
            "tau": comp.get("tau"),
            "aspect_max": comp.get("aspect_max"),
            "max_grow": comp.get("max_grow"),
            "slack_fraction": comp.get("slack_fraction"),
            "uncovered_mm3": comp.get("uncovered_mm3"),
            "uncovered_mm3_after_demote_zeroing": comp.get(
                "uncovered_mm3_after_demote_zeroing"
            ),
            "late_passes_run": comp.get("late_passes_run"),
            "late_runs": comp.get("late_runs"),
            "n_over_aspect_gate_after": comp.get("n_over_aspect_gate_after"),
        }
    if design_material_mm3 is not None:
        m_design = float(design_material_mm3)
        s_shipped = float(s["material_delivered_mm3"])
        deficit = m_design - s_shipped
        s["aggregate_deficit"] = {
            "design_material_mm3": m_design,
            "shipped_material_mm3": s_shipped,
            "deficit_mm3": deficit,
            "deficit_pct_points_of_box": 100.0 * deficit / box**3 if box else None,
            "demoted_mm3": s["material_demoted_mm3"],
            "refused_mm3": s["material_refused_mm3"],
            "shortfall_mm3": s["shortfall_mm3"],
            "uncovered_mm3_reported_by_module": comp.get("uncovered_mm3"),
            "note": "deficit = design material (result.npz seed radii) - shipped mesh volume; it is the aggregate fraction this run fails to deliver. `uncovered_mm3_reported_by_module` is the compensation module's own figure and is computed on Σtarget - Σvolume *before* the demoted bodies' baseline volumes were zeroed, so it understates the gap; the artifact-derived numbers above are the ones to quote.",
        }
    for key in ("demote", "refused_particle_ids", "volume_tol"):
        if key in rep:
            s.setdefault("carve_report", {})[key] = rep[key]
    if result_z is not None:
        try:
            from laguerre_core.chain import _obstacle_check as _obc

            _rep = _obc.penetration_report(art, result_z, film_mm=film_mm)
            _per = _rep.pop("_per_body")
            _pen = np.asarray(_per["pen_mm"], float)
            _tau = 0.0315
            _tol = 1e-06
            _room = "omega" if rep.get("obstacles_omega") else "box"
            s["interpenetration"] = {
                **_rep,
                "room": _room,
                "judge_tau_mm": _tau,
                "n_deeper_than_tau": int((_pen > _tau).sum()),
                "lp_tolerance_mm": _tol,
                "gate": "enforced" if _room == "omega" else "open",
                "note": "criterion = _obstacle_check.penetration_report over the DELIVERED fine bodies; 'gate: open' means this run used the box room, where the delivered body is only certified inside its box cell and may sit inside a coarse body (measured 19.90 % on F50)",
            }
            _ok, _msg = interpenetration_gate(
                _room,
                float(_rep["pen_mm_max"]),
                s["interpenetration"]["n_deeper_than_tau"],
                _tol,
                tau_mm=_tau,
                n_center_inside=int(_rep["n_center_inside"]),
            )
            if not _ok:
                raise SystemExit(_msg)
        except SystemExit:
            raise
        except Exception as exc:
            s["interpenetration"] = {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
    return (art, s)


def _phase_ledger(
    z,
    design_table,
    *,
    box: float,
    obstacle_volume_override: float | None = None,
    pores: dict | None = None,
    delivered: dict | None = None,
    bare_table=None,
) -> dict:
    rad = np.asarray(z["radii"], dtype=float)
    virt = (
        np.asarray(z["is_virtual"], dtype=bool)
        if "is_virtual" in z.files and len(np.asarray(z["is_virtual"])) == len(rad)
        else np.asarray(z["fine_ids"], dtype=np.int64) < 0
        if "fine_ids" in z.files
        else np.zeros(len(rad), dtype=bool)
    )
    fine_solid = float((4.0 / 3.0 * np.pi * rad[~virt] ** 3).sum())
    mortar_volume = float(np.asarray(z["target"], dtype=float)[virt].sum())
    coarse_wrap = (
        float(np.asarray(z["body_volume"], dtype=float).sum())
        if "body_volume" in z.files
        else None
    )
    coarse_bare_caliber = "none"
    coarse_solid = None
    if "body_semi_bare" in z.files:
        _bsb = np.asarray(z["body_semi_bare"], dtype=float)
        if _bsb.ndim == 2 and _bsb.shape[1] == 3:
            coarse_solid = float((4.0 / 3.0 * np.pi * _bsb.prod(axis=1)).sum())
            coarse_bare_caliber = "body_semi_bare"
    if coarse_solid is None:
        coarse_solid = (
            float(np.asarray(z["hull_volume"], dtype=float).sum())
            if "hull_volume" in z.files
            else float(
                np.asarray(z["body_volume"], dtype=float).sum()
                / max(float(z["hull_alpha"]) if "hull_alpha" in z.files else 1.0, 1e-12)
                ** 3
            )
        )
        coarse_bare_caliber = "hull_volume(fallback, may include the wrap body)"
    obstacle = float(
        obstacle_volume_override
        if obstacle_volume_override is not None
        else np.asarray(z["body_volume"], dtype=float).sum()
    )
    coarse_shell = max(0.0, obstacle - coarse_solid)
    fine_cells = float(np.asarray(z["target"], dtype=float)[~virt].sum())
    fine_shell = max(0.0, fine_cells - fine_solid)
    parts = {
        "coarse_solid": coarse_solid,
        "coarse_shell": coarse_shell,
        "fine_solid": fine_solid,
        "fine_shell": fine_shell,
        "mortar_cells": mortar_volume,
    }
    coarse_caliber = {
        "coarse_bare_mm3": coarse_solid,
        "coarse_bare_basis": coarse_bare_caliber,
        "coarse_wrap_mm3": coarse_wrap,
        "coarse_shell_mm3": coarse_shell,
        "note": "aggregate = **bare aggregate** (the true concave surface before wrap, the volume the delivered body normalizes to); shell = wrap body - bare aggregate = pit fill + convex-hull surface film (the coarse film budget caliber)",
    }
    total = float(sum(parts.values()))
    design = None
    if design_table is not None and "bare_target_volume" in getattr(
        design_table, "columns", []
    ):
        _d = np.asarray(design_table["bare_target_volume"], dtype=float)
        _sum = float(np.nansum(_d))
        if np.isnan(_d).any() or _d.size == (~virt).sum():
            _sum += coarse_solid
        design = _sum / box**3
    aggregate = (coarse_solid + fine_solid) / box**3
    paste = (coarse_shell + fine_shell + mortar_volume) / box**3
    void = float((pores or {}).get("void_fraction_of_box", 0.0))
    out = {
        "definition": "box = coarse solid + coarse shell + fine solid + fine shell + mortar cells; the shell is reserved texture room, its remainder is paste",
        "mm3": {k: round(v, 6) for k, v in parts.items()},
        "fraction_of_box": {k: round(v / box**3, 6) for k, v in parts.items()},
        "total_mm3": round(total, 6),
        "closure_rel_error": float(total / box**3 - 1.0),
        "aggregate_fraction": float(aggregate),
        "paste_fraction": float(paste),
        "paste_after_voids_fraction": float(paste - void),
        "void_fraction": void,
        "porosity_of_paste": float((pores or {}).get("porosity_of_paste", 0.0)),
        "n_pores": int((pores or {}).get("n_pores", 0)),
        "design_aggregate_fraction": design,
        "aggregate_error": None if design is None else float(aggregate - design),
        "coarse_caliber": coarse_caliber,
        "ok": None,
    }
    tol = 1e-06
    out["ok"] = bool(
        abs(out["closure_rel_error"]) < tol
        and (design is None or abs(out["aggregate_error"]) < 0.005)
    )
    out["three_phase_sum"] = float(aggregate + paste)
    out["three_phase_ok"] = bool(abs(aggregate + paste - 1.0) < tol)
    if delivered and delivered.get("available"):
        dv = float(delivered.get("material_delivered_mm3", 0.0))
        dc = delivered.get("coarse") or {}
        c_del = (
            float(dc["volume_mm3"])
            if dc.get("available") and dc.get("volume_mm3") is not None
            else coarse_solid
        )
        c_basis = dc.get("basis") if dc.get("available") else "nominal_hull_volume"
        frac = (c_del + dv) / box**3
        fine_bare_delivered = None
        fine_delivered_volume = None
        fine_delivery_caliber_rel_max = None
        fine_delivery_caliber_p50 = None
        fine_bare_note = "not evaluable"
        _fp = delivered.get("path")
        try:
            _src = bare_table if bare_table is not None else None
            if (
                _fp
                and Path(str(_fp)).exists()
                and (_src is not None)
                and ("target_volume" in getattr(_src, "columns", []))
            ):
                _b = np.load(str(_fp), allow_pickle=True)
                if "particle_ids" in _b.files and "refused" in _b.files:
                    _tv = np.asarray(_src["target_volume"], dtype=float)
                    _pid = np.asarray(_b["particle_ids"], np.int64)
                    _ok = ~np.asarray(_b["refused"], bool)
                    _sum_all = (
                        float(_tv[_pid].sum())
                        if _pid.size and _pid.max() < _tv.size
                        else None
                    )
                    _vdel = (
                        np.asarray(_b["volume"], float)[_ok]
                        if "volume" in _b.files
                        else np.zeros(int(_ok.sum()))
                    )
                    _bare_ok = _tv[_pid[_ok]]
                    fine_delivered_volume = float(_vdel.sum())
                    if _bare_ok.size:
                        _rel = np.abs(_vdel / np.maximum(_bare_ok, 1e-30) - 1.0)
                        fine_delivery_caliber_rel_max = float(_rel.max())
                        fine_delivery_caliber_p50 = float(np.median(_rel))
                    if _sum_all is not None and abs(
                        _sum_all - fine_solid
                    ) <= 0.01 * max(fine_solid, 1e-09):
                        if (
                            _sum_all is not None
                            and abs(_sum_all - fine_solid)
                            <= 0.01 * max(fine_solid, 1e-09)
                            and (fine_delivery_caliber_rel_max is not None)
                            and (fine_delivery_caliber_rel_max > 0.06)
                        ):
                            fine_bare_note = f"REJECTED: worst relative deviation of the delivered body from the bare-aggregate target {fine_delivery_caliber_rel_max:.4f} > 0.06 => the delivery target is not on the bare-aggregate caliber (`target_floor` is the **paste-coated** volume and cannot serve as a delivery target)"
                            fine_bare_delivered = None
                        else:
                            fine_bare_delivered = float(_bare_ok.sum())
                            fine_bare_note = f"sampling table `target_volume` indexed by particle_id;`V_deliv/V_bare-1` worst {fine_delivery_caliber_rel_max:.4f} (caliber gate passed)"
                    else:
                        fine_bare_note = f"REJECTED: Σ target_volume[particle_ids] = {_sum_all} ≠ fine_solid {fine_solid:.3f} (>1 %) => the thing passed in is not the sampling table; refusing this number"
        except Exception as exc:
            fine_bare_note = f"not evaluable ({type(exc).__name__})"
        fine_bare_delivered_note = fine_bare_note
        out["delivered"] = {
            "coarse_delivered_mm3": float(c_del),
            "coarse_delivered_basis": str(c_basis),
            "coarse_nominal_mm3": float(coarse_solid),
            "coarse_delivery_gap_mm3": float(c_del - coarse_solid),
            "fine_delivered_mm3": dv,
            "fine_demoted_mm3": float(delivered.get("material_demoted_mm3", 0.0)),
            "fine_refused_mm3": float(delivered.get("material_refused_mm3", 0.0)),
            "delivery_shortfall_mm3": float(delivered.get("shortfall_mm3", 0.0)),
            "delivered_aggregate_fraction": float(frac),
            "delivery_gap_vs_design": None if design is None else float(frac - design),
            "fine_bare_delivered_mm3": fine_bare_delivered,
            "fine_bare_delivered_note": fine_bare_delivered_note,
            "fine_delivered_volume_mm3": fine_delivered_volume,
            "fine_delivery_caliber_rel_max": fine_delivery_caliber_rel_max,
            "fine_delivery_caliber_rel_p50": fine_delivery_caliber_p50,
            "delivered_aggregate_fraction_bare": None
            if fine_bare_delivered is None
            else float((c_del + fine_bare_delivered) / box**3),
            "delivered_aggregate_gap_vs_design_bare": None
            if fine_bare_delivered is None or design is None
            else float((c_del + fine_bare_delivered) / box**3 - design),
            "note": "coarse **delivered** solid (the exported body's own volume: the delivered mesh when the run carries one, else the radial grid) + the fine volume actually shipped (material - demoted - refused - shortfall); the design basis above is unchanged and still the one the 5e-3 gate scores",
        }
    return out


CLIPPED_FORM_DIRTY_TOL = 1.02


def _unclipped_vertex_pca_form(vv, vptr, unc_vol, unc_area_sum, cell_ids, n_fine):
    psi = np.ones(n_fine)
    elo = np.ones(n_fine)
    fla = np.ones(n_fine)
    for k, cid in enumerate(np.asarray(cell_ids, dtype=np.int64)):
        v0, v1 = (int(vptr[cid]), int(vptr[cid + 1]))
        verts = vv[v0:v1]
        if len(verts) < 4:
            continue
        m = compute_morphology_metrics(
            verts, float(unc_vol[k]), float(unc_area_sum[cid]), clip=True
        )
        psi[cid] = m["sphericity"]
        elo[cid] = m["elongation"]
        fla[cid] = m["flatness"]
    return (psi, elo, fla)


_CLIP_CTX: dict | None = None


def _clip_form_chunk(idx: list[int]) -> tuple[list[int], list[float], np.ndarray]:
    from scipy.spatial import ConvexHull
    from laguerre_core.free_domain._fine_delivery import (
        unique_halfspaces,
        worker_threadpool_limits,
    )

    ctx = _CLIP_CTX
    rooms, verts, vptr, dirs = (ctx["rooms"], ctx["verts"], ctx["vptr"], ctx["dirs"])
    got: list[int] = []
    hv: list[float] = []
    rows: list[np.ndarray] = []
    with worker_threadpool_limits():
        for i in idx:
            v = verts[vptr[i] : vptr[i + 1]]
            if len(v) < 4:
                continue
            h = ConvexHull(v)
            nn, dd = unique_halfspaces(h.equations[:, :3], -h.equations[:, 3])
            rooms._hull[i] = (v, np.asarray(h.simplices, np.int64), nn, dd)
            got.append(int(i))
            hv.append(float(h.volume))
            rows.append(rooms.radial(int(i), dirs))
    out = np.zeros((len(got), len(dirs)))
    for m, r in enumerate(rows):
        out[m] = r
    return (got, hv, out)


def _clipped_fine_cell_form(
    z,
    obstacles,
    *,
    cache: Path | None = None,
    chunk: int = 8192,
    log=None,
    workers: int = 1,
) -> dict:
    from scipy.spatial import ConvexHull
    from laguerre_core.free_domain._carve import CarveTexture, icosphere
    from laguerre_core.free_domain._fine_delivery import (
        _rooms_from_arrays,
        attach_omega_constraints,
        unique_halfspaces,
    )
    from laguerre_core.chain.fine_cell_caliber_probe import ptp_form_batch

    fine_ids = np.asarray(z["fine_ids"], dtype=np.int64)
    n_real = int((fine_ids >= 0).sum())
    if n_real == 0:
        raise ValueError("result.npz has no real fine cells")
    if cache is not None and Path(cache).is_file():
        got = np.load(cache)
        if int(np.asarray(got["E"]).size) == n_real:
            if log is not None:
                log(f"  Ω′ morphology caliber: reusing cache {cache}")
            return {
                k: np.asarray(got[k])
                for k in (
                    "psi",
                    "E",
                    "F",
                    "star_volume",
                    "hull_over_free",
                    "room_valid",
                )
            }
    cp = np.asarray(z["cell_vert_ptr"], dtype=np.int64)
    cv = np.asarray(z["cell_verts"], dtype=float)
    free_v = np.asarray(z["free_volume"], dtype=float)
    pts = np.asarray(z["points"], dtype=float)
    vptr = cp[: n_real + 1] - cp[0]
    verts = cv[cp[0] : cp[n_real]].copy()
    cnt = np.diff(vptr)
    cen = np.zeros((n_real, 3))
    np.add.at(cen, np.repeat(np.arange(n_real), cnt), verts)
    cen /= np.maximum(cnt, 1)[:, None]
    rooms = _rooms_from_arrays(
        verts, vptr, cen, free_v[:n_real].copy(), seed=pts[:n_real]
    )
    _w = int(workers)
    if _w <= 0:
        _w = max(1, min(8, (os.cpu_count() or 2) - 1))
    _w = max(1, _w)
    attach_omega_constraints(rooms, obstacles, log=log, workers=_w)
    dirs, faces = icosphere(3)
    tex = CarveTexture(3)
    hull_vol = np.zeros(n_real)
    radial_pts = np.zeros((n_real, len(dirs)))
    rooms._hull.extend([None] * (rooms.n_cell - len(rooms._hull)))
    if _w > 1 and n_real > 4 * _w:
        global _CLIP_CTX
        parts = [p.tolist() for p in np.array_split(np.arange(n_real), _w * 4)]
        _CLIP_CTX = {"rooms": rooms, "verts": verts, "vptr": vptr, "dirs": dirs}
        if log is not None:
            from laguerre_core.free_domain._fine_delivery import (
                WORKER_THREADPOOL_LIMIT,
                threadpool_limits_available,
            )

            _cap = WORKER_THREADPOOL_LIMIT
            _cap_s = (
                "unlimited (threadpoolctl unavailable => honest degradation)"
                if (_cap is None or int(_cap) <= 0) or not threadpool_limits_available()
                else f"BLAS/OpenMP <= {int(_cap)} threads/worker"
            )
            log(
                f"  Ω′ morphology caliber: room rebuild {_w} worker x {len(parts)} chunks (per-cell independent => bit-for-bit identical to serial; {_cap_s})"
            )
        try:
            with mp.get_context("fork").Pool(_w) as pool:
                chunks = pool.map(_clip_form_chunk, parts, chunksize=1)
        finally:
            _CLIP_CTX = None
        for got, hv, rows in chunks:
            for m, i in enumerate(got):
                hull_vol[i] = hv[m]
                radial_pts[i] = rows[m]
    else:
        for i in range(n_real):
            v = verts[vptr[i] : vptr[i + 1]]
            if len(v) < 4:
                continue
            h = ConvexHull(v)
            nn, dd = unique_halfspaces(h.equations[:, :3], -h.equations[:, 3])
            rooms._hull[i] = (v, np.asarray(h.simplices, np.int64), nn, dd)
            hull_vol[i] = h.volume
            radial_pts[i] = rooms.radial(i, dirs)
    psi = np.ones(n_real)
    elo_new = np.ones(n_real)
    fla_new = np.ones(n_real)
    star_vol = np.zeros(n_real)
    for s in range(0, n_real, int(chunk)):
        e = min(n_real, s + int(chunk))
        radii_c = np.ascontiguousarray(radial_pts[s:e].T)
        elo_new[s:e], fla_new[s:e] = ptp_form_batch(
            radial_pts[s:e, :, None] * dirs[None, :, :], faces
        )
        v_tex, a_tex = tex.vol_area(radii_c)
        star_vol[s:e] = np.asarray(v_tex, float)
        psi[s:e] = (36.0 * np.pi * np.asarray(v_tex, float) ** 2) ** (
            1.0 / 3.0
        ) / np.maximum(np.asarray(a_tex, float), 1e-30)
    hull_over_free = hull_vol / np.maximum(free_v[:n_real], 1e-30)
    bad = (
        np.asarray(rooms.obs_bad_anchor, bool)
        if rooms.obs_bad_anchor is not None
        else np.zeros(n_real, bool)
    )
    out = {
        "psi": psi,
        "E": elo_new,
        "F": fla_new,
        "star_volume": star_vol,
        "hull_over_free": hull_over_free,
        "room_valid": ~bad & (star_vol > 0.0),
    }
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, dirs=dirs, faces=faces, **out)
    return out


def audit(
    result_path: Path,
    run_dir: Path,
    table_path: Path,
    out: Path,
    film: float,
    box: float,
    inflate: float = 1.1,
    seed: int = 2026,
    texture_dir: Path | None = None,
    obstacle_inflate: float = 1.1,
    volume_checkpoint: Path | None = None,
    clipped_form_cache: Path | None = None,
    fine_workers: int = 1,
    film_gate_mm: float | None = None,
    film_field: dict | None = None,
) -> dict:
    z = np.load(result_path, allow_pickle=True)
    pts, w, tgt, rad = (z["points"], z["weights"], z["target"], z["radii"])
    free_v, cell_ids = (z["free_volume"], z["cell_ids"])
    body_c, body_r, body_s = (z["body_center"], z["body_rot"], z["body_semi"])
    body_s_bare = (
        np.asarray(z["body_semi_bare"], dtype=float)
        if "body_semi_bare" in z.files
        else body_s
    )
    hulls_npz = None
    if "hull_verts" in z.files:
        hv = np.asarray(z["hull_verts"], dtype=float)
        hvptr = np.asarray(z["hull_vptr"], dtype=np.int64)
        hulls_npz = {
            "poly_vptr": hvptr,
            "poly_verts": hv
            / np.repeat(np.asarray(body_s, dtype=float), np.diff(hvptr), axis=0),
            "poly_fptr": np.asarray(z["hull_fptr"], dtype=np.int64),
            "poly_faces": np.asarray(z["hull_faces"], dtype=np.int64),
            "poly_envelope": np.asarray(z["hull_envelope"], dtype=float),
        }
    obs = ObstacleSet(
        center=body_c, rot=body_r, semi=body_s, **{} if hulls_npz is None else hulls_npz
    )
    n_fine, n_body = (len(pts), obs.n)
    limits = np.array([[0.0, box]] * 3)
    from laguerre_core.tessellation.tessellation_backend import (
        _load_geogram_compute_cells_arrays,
    )

    arr = _load_geogram_compute_cells_arrays()(
        np.ascontiguousarray(pts),
        np.ascontiguousarray(w),
        {"type": "box", "limits": limits},
    )
    unc_vol = np.asarray(arr["volumes"], dtype=float)
    unc_area_f = np.asarray(arr["face_areas"], dtype=float)
    fptr = np.asarray(
        arr["face_pts"] if "face_pts" in arr else arr["face_ptrs"], dtype=np.int64
    )
    fvp = np.asarray(arr["face_vert_ptrs"], dtype=np.int64)
    fv = np.asarray(arr["face_verts"], dtype=np.int64)
    vptr = np.asarray(arr["vert_ptrs"], dtype=np.int64)
    vv = np.asarray(arr["verts"], dtype=float)
    fadj = np.asarray(arr["face_adjacent"], dtype=np.int64)
    unc_vol_by_seed = np.zeros(n_fine)
    unc_vol_by_seed[np.asarray(z["cell_ids"], dtype=np.int64)] = unc_vol
    unc_area_sum = np.zeros(n_fine)
    np.add.at(
        unc_area_sum,
        np.repeat(np.asarray(z["cell_ids"], dtype=np.int64), np.diff(fptr)),
        unc_area_f,
    )
    free = FreeCells.from_backend(arr)
    clip = clip_cells(free, obs)
    owner = np.repeat(np.asarray(cell_ids, dtype=np.int64), np.diff(clip.pair_ptr))
    body_cuts = np.zeros(n_fine, dtype=np.int64)
    np.add.at(body_cuts, owner, (clip.pair_volume > 0).astype(np.int64))
    ids = pd.read_csv(run_dir / "csv" / f"{run_dir.name}_per_particle.csv")
    table = pd.read_csv(table_path)
    if volume_checkpoint is None:
        volume_checkpoint = run_dir / f"{run_dir.name}_volume_checkpoint.npz"
        if not volume_checkpoint.is_file():
            raise FileNotFoundError(
                f"stage-2 volume checkpoint not found: {volume_checkpoint}\n  a resumed stage-2 run does not write its own; run the chain with --volume-checkpoint <path> (it also gives the solve stage the same file)"
            )
    ckpt = np.load(volume_checkpoint, allow_pickle=True)
    is_real = ckpt["is_real"]
    real_idx = np.flatnonzero(is_real)
    coarse = ids[ids.target_diameter >= COARSE_D].reset_index(drop=True)
    coarse_src = None
    if len(coarse) == 0:
        _te = run_dir / "te_sampling_table.csv"
        if _te.is_file():
            _tab = pd.read_csv(_te)
            coarse_src = _tab
            coarse = _tab.rename(columns={"particle_id": "global_particle_idx"})
    keep_coarse = np.zeros(len(ckpt["points"]), dtype=bool)
    keep_coarse[real_idx[coarse.global_particle_idx.to_numpy()]] = True
    fine_mask = is_real & ~keep_coarse
    diam_all = np.full(len(ckpt["points"]), np.nan)
    diam_all[real_idx] = ckpt["diameters"]
    if "fine_ids" in z.files and len(z["fine_ids"]) == n_fine:
        fine_ids = np.asarray(z["fine_ids"], dtype=np.int64)
        is_virt = fine_ids < 0
        fine_diam = np.where(
            is_virt,
            2.0 * np.asarray(rad, dtype=float),
            diam_all[np.maximum(fine_ids, 0)],
        )
    else:
        fine_slots = np.flatnonzero(fine_mask)
        placed, ok_first, obs_ordered, bare_semi = _rebuild_placement(
            table,
            ids,
            fine_slots,
            ckpt["points"],
            diam_all,
            inflate,
            film,
            box,
            seed,
            obstacle_inflate=obstacle_inflate,
            obstacle_shape=str(z["obstacle_shape"])
            if "obstacle_shape" in z.files
            else "hull",
            hull_vertices=int(z["hull_vertices"]) if "hull_vertices" in z.files else 60,
            hull_placement=str(z["hull_placement"])
            if "hull_placement" in z.files
            else "direct",
            hull_n_dirs=int(z["hull_n_dirs"]) if "hull_n_dirs" in z.files else 162,
        )
        tree = cKDTree(placed)
        dist, placed_idx = tree.query(pts, k=1)
        if dist.max() > 1e-09:
            raise SystemExit("result points do not match the rebuilt placement")
        fine_ids = fine_slots[placed_idx]
        is_virt = np.zeros(n_fine, dtype=bool)
        fine_diam = diam_all[fine_ids]
        body_c, body_r, body_s = (obs_ordered.center, obs_ordered.rot, obs_ordered.semi)
        body_s_bare = bare_semi
        obs = obs_ordered
    fine_bare = 4.0 / 3.0 * np.pi * rad**3
    real = ~is_virt
    n_virt = int(is_virt.sum())
    rows = []
    for i in np.flatnonzero(real):
        rows.append(
            {
                "target_diameter": float(fine_diam[i]),
                "solver_cell_target_volume": float(tgt[i]),
                "solver_cell_actual_volume": float(free_v[i]),
                "bare_target_volume": float(fine_bare[i]),
            }
        )
    body_bare = 4.0 / 3.0 * np.pi * np.prod(body_s_bare, axis=1)
    for j in range(n_body):
        rows.append(
            {
                "target_diameter": float(
                    2.0 * (3.0 * body_bare[j] / (4.0 * np.pi)) ** (1 / 3)
                ),
                "solver_cell_target_volume": float(body_bare[j]),
                "solver_cell_actual_volume": float(body_bare[j]),
                "bare_target_volume": float(body_bare[j]),
            }
        )
    pdf = compute_pdf_error(rows, None, n_bins=20)
    tbl = table.set_index("particle_id")
    coarse_ids = list(coarse.global_particle_idx)
    fine_tbl = tbl.loc[list(fine_ids[real])]
    _csrc = coarse_src.set_index("particle_id") if coarse_src is not None else tbl
    target_d = np.concatenate(
        [
            _csrc.loc[coarse_ids, "target_diameter"].to_numpy(dtype=float),
            fine_tbl["target_diameter"].to_numpy(dtype=float),
        ]
    )
    target_v = np.concatenate(
        [
            _csrc.loc[coarse_ids, "target_volume"].to_numpy(dtype=float),
            fine_tbl["target_volume"].to_numpy(dtype=float),
        ]
    )
    ach_d = np.concatenate(
        [
            2.0 * (3.0 * body_bare / (4.0 * np.pi)) ** (1 / 3),
            np.asarray(fine_diam)[real],
        ]
    )
    ach_v = np.concatenate([body_bare, fine_bare[real]])
    d_lo = max(float(np.nanmin(target_d)), 0.001)
    d_hi = float(np.nanmax(target_d))
    sieves = np.exp(np.linspace(np.log(d_lo), np.log(d_hi), 24))
    passing = []
    for s in sieves:
        passing.append(
            {
                "sieve_mm": float(s),
                "target_passing": float(target_v[target_d <= s].sum() / target_v.sum()),
                "achieved_passing": float(ach_v[ach_d <= s].sum() / ach_v.sum()),
            }
        )
    psd_pass_l1 = float(
        np.mean([abs(p["achieved_passing"] - p["target_passing"]) for p in passing])
    )
    psd = {
        "solver_cell_basis": pdf,
        "bare_passing": passing,
        "bare_passing_mean_abs_dev": psd_pass_l1,
        "bare_passing_max_abs_dev": float(
            max((abs(p["achieved_passing"] - p["target_passing"]) for p in passing))
        ),
    }
    lineage = _load_lineage(Path(result_path).parent, z)
    if lineage is not None and lineage.get("frame") is not None:
        frame = lineage["frame"]
        if {"solver_cell_target_volume", "solver_cell_actual_volume"}.issubset(
            frame.columns
        ):
            rows_table = [
                {
                    "solver_cell_target_volume": float(t),
                    "solver_cell_actual_volume": float(a),
                }
                for t, a in zip(
                    frame["solver_cell_target_volume"],
                    frame["solver_cell_actual_volume"],
                    strict=True,
                )
            ]
            psd["table_basis"] = {
                **compute_pdf_error(rows_table, None, n_bins=20),
                "definition": "the sampling table's per-cell allocation vs the delivered (unclipped) cell volumes",
            }
        tab_sum = (
            float(np.asarray(frame["solver_cell_target_volume"], dtype=float).sum())
            if "solver_cell_target_volume" in frame.columns
            else float("nan")
        )
        sol_sum = (
            float(np.asarray(frame["converged_cell_target_volume"], dtype=float).sum())
            if "converged_cell_target_volume" in frame.columns
            else float("nan")
        )
        psd["target_basis"] = {
            "delivered": str(lineage.get("target_basis", "unknown")),
            "evidence": str(lineage.get("target_basis_evidence", "")),
            "lineage_csv": lineage["csv"],
            "lineage_verified": bool(lineage.get("ok", False)),
            "result_cross_check": lineage.get("result_cross_check"),
            "n_cells": int(len(frame)),
            "table_target_sum_mm3": tab_sum,
            "converged_target_sum_mm3": sol_sum,
            "volume_moved_to_paste_mm3": tab_sum - sol_sum,
            "n_cells_at_floor": int(np.asarray(frame["at_floor"], dtype=bool).sum())
            if "at_floor" in frame.columns
            else None,
            "basis_drift_pct_median": float(
                np.median(np.asarray(frame["target_basis_drift_pct"], dtype=float))
            )
            if "target_basis_drift_pct" in frame.columns
            else None,
        }
    else:
        psd["target_basis"] = {
            "delivered": "unrecorded",
            "lineage_csv": None,
            "note": "no csv/<artifact>_per_particle.csv: this run predates the two-column record.  Write it from the existing artifacts with chain/free_domain_lineage.py --artifact <dir> --run <production dir> --write",
        }
    psi_old, elo_old, fla_old = _unclipped_vertex_pca_form(
        vv, vptr, unc_vol, unc_area_sum, cell_ids, n_fine
    )
    fine_real_idx = np.flatnonzero(real)
    n_real = int(fine_real_idx.size)
    caliber_ok = "hull_verts" in z.files
    form = (
        _clipped_fine_cell_form(
            z, obs, cache=clipped_form_cache, log=None, workers=int(fine_workers)
        )
        if caliber_ok
        else None
    )
    psi = np.ones(n_fine)
    elo = np.ones(n_fine)
    fla = np.ones(n_fine)
    fine_valid = np.ones(n_real, bool)
    if form is not None:
        psi[fine_real_idx] = form["psi"]
        elo[fine_real_idx] = form["E"]
        fla[fine_real_idx] = form["F"]
        fine_valid = (
            np.asarray(form["room_valid"], bool)
            & np.isfinite(form["E"])
            & np.isfinite(form["F"])
        )
    else:
        psi[fine_real_idx] = psi_old[fine_real_idx]
        elo[fine_real_idx] = elo_old[fine_real_idx]
        fla[fine_real_idx] = fla_old[fine_real_idx]
    semi = np.sort(body_s_bare, axis=1)[:, ::-1]
    body_psi = ellipsoid_sphericity(body_s_bare)
    body_elo = semi[:, 0] / semi[:, 1]
    body_fla = semi[:, 1] / semi[:, 2]
    tgt_psi = np.concatenate(
        [
            _csrc.loc[coarse_ids, "Geometry_Sphericity"].to_numpy(float),
            fine_tbl["Geometry_Sphericity"].to_numpy(float),
        ]
    )
    tgt_elo = np.concatenate(
        [
            _csrc.loc[coarse_ids, "Geometry_Elongation"].to_numpy(float),
            fine_tbl["Geometry_Elongation"].to_numpy(float),
        ]
    )
    tgt_fla = np.concatenate(
        [
            _csrc.loc[coarse_ids, "Geometry_Flatness"].to_numpy(float),
            fine_tbl["Geometry_Flatness"].to_numpy(float),
        ]
    )
    ach_psi = np.concatenate([body_psi, psi[fine_real_idx][fine_valid]])
    ach_elo = np.concatenate([body_elo, elo[fine_real_idx][fine_valid]])
    ach_fla = np.concatenate([body_fla, fla[fine_real_idx][fine_valid]])
    clipped_frac = np.zeros(n_fine)
    clipped_frac[np.asarray(cell_ids, dtype=np.int64)] = 1.0 - free_v[
        np.asarray(cell_ids, dtype=np.int64)
    ] / np.maximum(unc_vol_by_seed[np.asarray(cell_ids, dtype=np.int64)], 1e-30)
    morph = {}
    for name, ach, tar in (
        (
            "sphericity",
            ach_psi,
            np.concatenate([tgt_psi[:n_body], tgt_psi[n_body:][fine_valid]]),
        ),
        (
            "elongation",
            ach_elo,
            np.concatenate([tgt_elo[:n_body], tgt_elo[n_body:][fine_valid]]),
        ),
        (
            "flatness",
            ach_fla,
            np.concatenate([tgt_fla[:n_body], tgt_fla[n_body:][fine_valid]]),
        ),
    ):
        err = np.abs(ach - tar) / tar * 100.0
        morph[name] = {
            "mean_pct": float(err.mean()),
            "p95_pct": float(np.percentile(err, 95)),
            "target_mean": float(tar.mean()),
            "actual_mean": float(ach.mean()),
            "coarse_mean_pct": float(err[:n_body].mean()),
            "fine_mean_pct": float(err[n_body:].mean()),
            "fine_p95_pct": float(np.percentile(err[n_body:], 95)),
            "fine_n": int(fine_valid.sum()),
        }
    legacy = {}
    for name, ach_old, tar in (
        ("sphericity", np.concatenate([body_psi, psi_old[real]]), tgt_psi),
        ("elongation", np.concatenate([body_elo, elo_old[real]]), tgt_elo),
        ("flatness", np.concatenate([body_fla, fla_old[real]]), tgt_fla),
    ):
        err = np.abs(ach_old - tar) / tar * 100.0
        legacy[name] = {
            "mean_pct": float(err.mean()),
            "p95_pct": float(np.percentile(err, 95)),
            "coarse_mean_pct": float(err[:n_body].mean()),
            "fine_mean_pct": float(err[n_body:].mean()),
            "fine_p95_pct": float(np.percentile(err[n_body:], 95)),
            "fine_n": n_real,
        }
    morph["legacy_unclipped_vertex_pca"] = {
        **legacy,
        "note": "diagnostic only (legacy caliber): unclipped Laguerre cells (arr['verts']) scored with vertex-weighted PCA and unclipped volume/area. The contradiction was that the same block already measured clipped_frac. Kept so the old 49.33 %-class reading stays traceable.",
    }
    morph["caliber"] = {
        "fine_cell": "clipped Omega' room = attach_omega_constraints + FineRooms.radial (icosphere subdiv 3)",
        "e_f_ruler": "compute_target_form_ratios batch (ptp_form_batch): area-weighted frame + vertex ptp",
        "psi_ruler": "CarveTexture.sphericity (fan volume / area, same as carve_in_cell)",
        "available": bool(caliber_ok),
        "fine_excluded_no_room": int(n_real - int(fine_valid.sum())),
        "legacy_column": "legacy_unclipped_vertex_pca",
    }
    if form is not None:
        hf = np.asarray(form["hull_over_free"], float)[fine_valid]
        morph["fine_hull_over_free"] = _stats(hf)
        morph["fine_hull_over_free_gt_1.02_share"] = (
            float((hf > CLIPPED_FORM_DIRTY_TOL).mean()) if hf.size else 0.0
        )
    morph["fine_clipped_volume_fraction"] = _stats(clipped_frac[real])
    morph["fine_cells_clipped_gt_10pct"] = int((clipped_frac[real] > 0.1).sum())
    rel_v = np.abs(free_v[is_virt] - tgt[is_virt]) / np.maximum(tgt[is_virt], 1e-30)
    mortar = {
        "n": n_virt,
        "volume_sum": float(free_v[is_virt].sum()),
        "target_sum": float(tgt[is_virt].sum()),
        "d_eq_median_mm": float(np.median((6.0 * free_v[is_virt] / np.pi) ** (1 / 3)))
        if n_virt
        else 0.0,
        "volume_error_rms_pct": float(np.sqrt((rel_v**2).mean()) * 100)
        if n_virt
        else 0.0,
        "volume_error_max_pct": float(rel_v.max() * 100) if n_virt else 0.0,
        "film_violations": 0,
    }
    if film_field is None:
        film_field = _film_gate.load_film_field(out, result_path.parent)
    _fg = _film_gate.resolve_film_gate(film, film_field)
    if film_gate_mm is None:
        gate_mm = float(_fg["gate_mm"])
        gate_basis = str(_fg["basis"])
    else:
        gate_mm = float(film_gate_mm)
        gate_basis = "explicit override (film_gate_mm=)"
    print(
        f"[film gate] {gate_mm * 1000.0:.2f} µm  source: {gate_basis}  (CLI --film = {float(film) * 1000.0:.2f} µm, field_active={_fg['field_active']})"
    )
    bb_min = np.inf
    rng_s = np.random.default_rng(0)
    all_idx = np.arange(n_body)
    body_normals = [
        obs.body_halfspaces(j)[0] if obs.kind[j] == 1 else None for j in range(n_body)
    ]
    body_offsets = [
        obs.body_halfspaces(j)[1] if obs.kind[j] == 1 else None for j in range(n_body)
    ]
    for j in range(n_body):
        if obs.kind[j] == 1:
            from laguerre_core.free_domain._polytope import surface_samples

            wvj, flj = obs.body_mesh(j)
            surf = surface_samples(wvj, flj, n_per_face=12, seed=j)
        else:
            u = rng_s.normal(size=(768, 3))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            surf = u * body_s[j] @ body_r[j].T + body_c[j]
        others = np.delete(all_idx, j)
        ell = [int(o) for o in others if obs.kind[o] == 0]
        if ell:
            nb = len(ell)
            d = point_ellipsoid_distance_batched(
                np.tile(surf, (nb, 1)),
                np.repeat(body_c[ell], len(surf), axis=0),
                np.repeat(body_r[ell], len(surf), axis=0),
                np.repeat(body_s[ell], len(surf), axis=0),
            )
            bb_min = min(bb_min, float(d.min()))
        for o in others:
            if obs.kind[o] != 1:
                continue
            loose = np.maximum(surf @ body_normals[o].T - body_offsets[o], 0.0).max(
                axis=1
            )
            cand = np.flatnonzero(loose < max(float(film), gate_mm))
            if cand.size:
                bb_min = min(bb_min, float(obs.distances(surf[cand], o).min()))
            else:
                bb_min = min(bb_min, float(loose.min()))
    fb = np.full(n_fine, np.inf)
    tree_p = cKDTree(pts)
    for j in range(n_body):
        reach = float(obs.reach_radius[j]) + rad.max() + 0.5
        idxb = np.asarray(tree_p.query_ball_point(body_c[j], reach), dtype=np.int64)
        if not len(idxb):
            continue
        d = obs.distances(pts[idxb], j)
        fb[idxb] = np.minimum(fb[idxb], d - rad[idxb])
    cen = np.asarray(arr["centroids"], dtype=float)
    s_scale = np.zeros(n_fine)
    s_scale[np.asarray(cell_ids, dtype=np.int64)] = np.clip(
        fine_bare[np.asarray(cell_ids, dtype=np.int64)]
        / np.maximum(free_v[np.asarray(cell_ids, dtype=np.int64)], 1e-30),
        1e-06,
        1000000.0,
    ) ** (1.0 / 3.0)
    owner_all = np.repeat(np.asarray(cell_ids, dtype=np.int64), np.diff(fptr))
    bis = (fadj >= 0) & (fadj < n_fine) & (owner_all < fadj) & (clip.face_free_area > 0)
    ii = owner_all[bis]
    jj = fadj[bis]
    fidx = np.flatnonzero(bis)
    n_all = np.asarray(arr["face_normals"], dtype=float)
    n_all = n_all / np.maximum(np.linalg.norm(n_all, axis=1, keepdims=True), 1e-300)
    counts_f = np.diff(fvp)
    owner_f = np.repeat(np.asarray(cell_ids, dtype=np.int64), np.diff(fptr))
    gidx = np.repeat(vptr[owner_f], counts_f) + fv
    vsum = np.add.reduceat(vv[gidx], fvp[:-1], axis=0)
    fc_all = vsum / np.maximum(counts_f[:, None], 1.0)
    nvec = n_all[fidx]
    fc = fc_all[fidx]
    di = np.abs(np.einsum("ij,ij->i", nvec, cen[ii] - fc))
    dj = np.abs(np.einsum("ij,ij->i", nvec, cen[jj] - fc))
    gaps = di * (1.0 - s_scale[ii]) + dj * (1.0 - s_scale[jj])
    gap_pairs_arr = np.stack([ii, jj], axis=1)
    _gate_cmp = _film_gate_comparisons(gate_mm, float(bb_min), fb)
    film_audit = {
        "enforced_film_mm": gate_mm,
        "enforced_film_basis": gate_basis,
        "film_gate_mm": gate_mm,
        "film_scalar_cli_mm": float(film),
        "film_field_active": bool(_fg["field_active"]),
        "film_field_provenance": _fg["provenance"],
        "body_body_min_gap_mm": float(bb_min),
        "body_body_min_gap_ok": _gate_cmp["body_body_min_gap_ok"],
        "fine_body_gap": _stats(fb[np.isfinite(fb)]),
        "fine_body_min_gap_ok": _gate_cmp["fine_body_min_gap_ok"],
        "fine_body_violations": _gate_cmp["fine_body_violations"],
        "fine_fine_homothetic_gap": _stats(gaps),
        "fine_fine_negative_fraction": float((gaps < 0).mean()) if gaps.size else 0.0,
        "fine_fine_le_10p5um_fraction": float((gaps <= 0.0105).mean())
        if gaps.size
        else 0.0,
    }
    z_face = np.zeros(n_fine)
    np.add.at(z_face, ii, np.ones(len(ii)))
    d_min = float(np.nanmin(fine_diam))
    agg_ok = rad >= 0.5 * d_min
    agg_pairs = agg_ok[ii] & agg_ok[jj]
    z_face_agg = np.zeros(n_fine)
    np.add.at(z_face_agg, ii[agg_pairs], np.ones(int(agg_pairs.sum())))
    z_body = body_cuts.astype(float)
    z_topo = z_face + z_body
    z_topo_agg = z_face_agg + z_body
    z_thresh = {f"gap<={t}mm": np.zeros(n_fine) for t in GAP_THRESHOLDS}
    for a, b, g in zip(gap_pairs_arr[:, 0], gap_pairs_arr[:, 1], gaps, strict=True):
        for t in GAP_THRESHOLDS:
            if g <= t:
                z_thresh[f"gap<={t}mm"][a] += 1
                z_thresh[f"gap<={t}mm"][b] += 1
    bin_id = np.digitize(fine_diam, BIN_EDGES) - 1
    z_rep = {
        "definition": "Z = shared Laguerre faces (free area>0) + bodies cutting the cell",
        "z_topological": _stats(z_topo),
        "z_face_only": _stats(z_face),
        "z_face_agg_only": _stats(z_face_agg),
        "z_topological_agg": _stats(z_topo_agg),
        "agg_neighbour_filter": f"bare radius >= 0.5 * d_min ({0.5 * d_min:.4g} mm)",
        "z_body_cuts": _stats(z_body),
        "z_by_bin": {},
        "thresholds": {},
    }
    for b in range(len(BIN_EDGES) - 1):
        m = bin_id == b
        if m.sum() < 5:
            continue
        z_rep["z_by_bin"][f"[{BIN_EDGES[b]},{BIN_EDGES[b + 1]})"] = {
            "n": int(m.sum()),
            "z_topological_mean": float(z_topo[m].mean()),
            "z_topological_agg_mean": float(z_topo_agg[m].mean()),
            "z_face_mean": float(z_face[m].mean()),
        }
    for t in GAP_THRESHOLDS:
        zt = z_thresh[f"gap<={t}mm"]
        z_rep["thresholds"][f"{t}mm"] = {
            "mean": float(zt.mean()),
            "median": float(np.median(zt)),
            "frac_ge_4": float((zt >= 4).mean()),
            "by_bin": {
                f"[{BIN_EDGES[b]},{BIN_EDGES[b + 1]})": float(zt[bin_id == b].mean())
                for b in range(len(BIN_EDGES) - 1)
                if (bin_id == b).sum() >= 5
            },
        }
    _mtd_target_by_id = pd.Series(
        fine_tbl["Surface_MTD"].to_numpy(dtype=float)
        / (3.0 * fine_tbl["target_volume"].to_numpy(dtype=float) / (4.0 * np.pi))
        ** (1.0 / 3.0),
        index=fine_tbl.index,
    )
    fine_art, fine_deliv = _fine_delivery(
        (out, Path(result_path).parent),
        np.asarray(z["fine_ids"], dtype=np.int64),
        box=float(box),
        design_material_mm3=float(fine_bare[real].sum()),
        result_z=z,
        film_mm=float(film),
        mtd_target_by_id=_mtd_target_by_id,
        bind_mtd_target=None,
    )
    if fine_deliv is not None:
        fine_deliv["coarse"] = _delivered_coarse_solid(texture_dir)
    texture_report = None
    if texture_dir is not None:
        from laguerre_core.surface_texture._body_envelope import body_radial

        csvs = sorted(
            (
                p
                for pat in (
                    "free_domain_diagnostics_*.csv",
                    "texture_diagnostics_*.csv",
                    "mollon_diagnostics_*.csv",
                )
                for p in Path(texture_dir).glob(pat)
            )
        )
        npzs = sorted(Path(texture_dir).glob("enhanced_packing_*.npz"))
        if not csvs or not npzs:
            raise SystemExit(f"no surface texture artifacts under {texture_dir}")
        md = pd.read_csv(csvs[-1]).set_index("aggregate_id")
        mz = np.load(npzs[-1], allow_pickle=True)
        aid = np.asarray(mz["aggregate_ids"], dtype=np.int64)
        md = md.reindex(aid)
        r_vals = np.asarray(mz["r_values"], dtype=float)
        ico_v = np.asarray(mz["icosphere_vertices"], dtype=float)
        m_centroids = np.asarray(mz["centroids"], dtype=float)
        _mesh = None
        if "surface_verts" in mz.files:
            _mesh = {
                "verts": np.asarray(mz["surface_verts"], float),
                "vptr": np.asarray(mz["surface_vptr"], np.int64),
                "faces": np.asarray(mz["surface_faces"], np.int64),
                "fptr": np.asarray(mz["surface_fptr"], np.int64),
            }
        _deliv_coarse = load_delivered_coarse(Path(texture_dir).parent)
        ratio = np.zeros(len(aid))
        ratio_res = np.zeros(len(aid))
        _hvres = np.asarray(z["hull_verts"], float) if "hull_verts" in z.files else None
        _hfres = (
            np.asarray(z["hull_faces"], np.int64) if "hull_faces" in z.files else None
        )
        _hvptr = (
            np.asarray(z["hull_vptr"], np.int64) if "hull_vptr" in z.files else None
        )
        _hfptr = (
            np.asarray(z["hull_fptr"], np.int64) if "hull_fptr" in z.files else None
        )
        from laguerre_core.free_domain._polytope import radial_function

        for k, a in enumerate(aid):
            if int(a) not in md.index:
                ratio[k] = np.nan
                continue
            row = md.loc[int(a)]
            if hulls_npz is not None:
                v0, v1 = (
                    int(hulls_npz["poly_vptr"][int(a)]),
                    int(hulls_npz["poly_vptr"][int(a) + 1]),
                )
                hv = hulls_npz["poly_verts"][v0:v1] * body_s[int(a)]
                hf = (
                    hulls_npz["poly_faces"][
                        hulls_npz["poly_fptr"][int(a)] : hulls_npz["poly_fptr"][
                            int(a) + 1
                        ]
                    ]
                    - v0
                )
                bound = radial_function(ico_v @ body_r[int(a)], hv, hf)
            else:
                bound = body_radial(
                    ico_v,
                    float(row["bare_target_volume"]),
                    float(row["target_elongation"]),
                    float(row["target_flatness"]),
                    kappa=1.0,
                    inflate=float(obstacle_inflate),
                    rot=body_r[int(a)],
                )
            ratio[k] = float(np.max(r_vals[k] / bound))
            if _hvres is not None and int(a) + 1 < len(_hvptr):
                _v0, _v1 = (int(_hvptr[int(a)]), int(_hvptr[int(a) + 1]))
                _f0, _f1 = (int(_hfptr[int(a)]), int(_hfptr[int(a) + 1]))
                _pts = _hvres[_v0:_v1]
                _tri = _hfres[_f0:_f1] - _v0
                if len(_pts) >= 4 and len(_tri):
                    _dirs_k = ico_v if _mesh is not None else ico_v @ body_r[int(a)]
                    _bnd = radial_function(_dirs_k, _pts, _tri, origin=np.zeros(3))
                    ratio_res[k] = float(np.max(r_vals[k] / np.maximum(_bnd, 1e-30)))
        psi_fin = md["final_surface_sphericity"].to_numpy(dtype=float)
        elo_fin = md["final_elongation"].to_numpy(dtype=float)
        fla_fin = md["final_flatness"].to_numpy(dtype=float)
        psi_tar = md["sphericity_target"].to_numpy(dtype=float)
        elo_tar = md["target_elongation"].to_numpy(dtype=float)
        fla_tar = md["target_flatness"].to_numpy(dtype=float)
        amp = md["texture_amplitude_mult"].to_numpy(dtype=float)
        _n_bod = len(aid)
        _tgt_tbl = {
            "sphericity": np.asarray(
                _csrc.loc[coarse_ids, "Geometry_Sphericity"].to_numpy(float)
            ),
            "elongation": np.asarray(
                _csrc.loc[coarse_ids, "Geometry_Elongation"].to_numpy(float)
            ),
            "flatness": np.asarray(
                _csrc.loc[coarse_ids, "Geometry_Flatness"].to_numpy(float)
            ),
        }
        _tgt_diag = {"sphericity": psi_tar, "elongation": elo_tar, "flatness": fla_tar}
        _align_dev = {
            k: float(np.max(np.abs(_tgt_diag[k] - _tgt_tbl[k][:_n_bod])))
            if len(_tgt_tbl[k]) >= _n_bod and _n_bod
            else float("inf")
            for k in ("sphericity", "elongation", "flatness")
        }
        _align_ok = bool(_n_bod and all((v <= 1e-09 for v in _align_dev.values())))
        _mtd_tbl = None
        if {"Surface_MTD", "target_volume"} <= set(_csrc.columns):
            _tv = _csrc.loc[coarse_ids, "target_volume"].to_numpy(dtype=float)
            _mtd_tbl = np.asarray(
                _csrc.loc[coarse_ids, "Surface_MTD"].to_numpy(dtype=float), float
            ) / (3.0 * _tv / (4.0 * np.pi)) ** (1.0 / 3.0)
        _delivered_form = {
            "sphericity": psi_fin,
            "elongation": elo_fin,
            "flatness": fla_fin,
        }
        _placed_proxy = None
        try:
            if len(body_psi) >= _n_bod:
                _placed_proxy = {
                    "sphericity": np.asarray(body_psi, float)[:_n_bod],
                    "elongation": np.asarray(body_elo, float)[:_n_bod],
                    "flatness": np.asarray(body_fla, float)[:_n_bod],
                }
        except (IndexError, ValueError):
            _placed_proxy = None
        _bare = _bare_aggregate_fidelity(
            _delivered_form,
            _tgt_diag,
            placed_proxy=_placed_proxy,
            caliber="radial_field — ψ/E/F from carve diagnostics `final_surface_sphericity/final_elongation/final_flatness` (fan_vol_area on the DELIVERED mesh's inscribed radial resampling, 642 dirs). NOT the delivered-mesh caliber: `coarse_final_concavity` reads the exported mesh (enhanced_packing_carve.npz) and the two agree only up to the radial-representation deficit.",
        )
        _bare["alignment"] = {
            "rule": "diagnostics rows reindexed by result.npz::aggregate_ids; body k <-> sampling-table row coarse_ids[k] (= list(coarse.global_particle_idx))",
            "n_bodies": int(_n_bod),
            "target_vs_table_max_abs_dev": _align_dev,
            "passed": _align_ok,
            "note": "per-particle comparison is only meaningful when the diagnostic targets equal the sampling-table rows; otherwise this block reports the mismatch instead of a gate reading",
        }
        if not _align_ok:
            _bare["gate"]["passed"] = False
            _bare["gate"]["note"] = (
                "body order NOT aligned with the sampling table — gate not evaluable"
            )
        texture_report = {
            "dir": str(texture_dir),
            "n_surfaces": int(len(md)),
            "obstacle_inflate": float(obstacle_inflate),
            "obstacle_bound": "alpha x hull"
            if hulls_npz is not None
            else "bare ellipsoid x inflate",
            "contested_body_unknown": False,
            "coarse_bare_aggregate_fidelity": _bare,
            "coarse_final_sphericity": {
                "mean_pct": float((np.abs(psi_fin - psi_tar) / psi_tar).mean() * 100),
                "max_pct": float((np.abs(psi_fin - psi_tar) / psi_tar).max() * 100),
                "target_mean": float(psi_tar.mean()),
                "actual_mean": float(psi_fin.mean()),
                "basis": "surface_psi vs the SAMPLING TABLE — this is the BARE-AGGREGATE gate column (see coarse_bare_aggregate_fidelity); the hull column below is informational and belongs to the wrap/obstacle class",
            },
            "coarse_final_hull_sphericity": {
                **_hull_sphericity_block(m_centroids, r_vals, ico_v, mesh=_mesh),
                "angularity_source": "delivered_mesh"
                if _mesh is not None
                else "radial_grid",
                "basis": "INFORMATIONAL: hull psi vs the WRAP/hull class (library LS-coarse median 0.860, solidity == 1). The bare-aggregate gate is coarse_bare_aggregate_fidelity (surface psi/E/F vs the sampling table, per particle)",
                "real_hull_psi_band": {
                    "median": 0.86,
                    "source": "wrap/hull reference class, order-25 LS-coarse hulls (n=158)",
                },
            },
            "coarse_final_spikiness": _coarse_spikiness(_deliv_coarse),
            "coarse_final_concavity": _concavity_block(
                r_vals,
                ico_v,
                _ico_faces(len(ico_v)),
                mesh=_deliv_coarse,
                targets=_mtd_tbl[:_n_bod]
                if _mtd_tbl is not None and _align_ok
                else None,
                target_hit_min=MTD_TARGET_HIT_MIN
                if _mtd_tbl is not None and _align_ok
                else None,
            )
            if _deliv_coarse is not None
            else {
                "available": False,
                "error": "no enhanced_packing_carve.npz export — the gate reads the EXPORTED body, not the texture-stage surface_* (see load_delivered_coarse)",
                "reading_source": "unavailable",
            },
            "coarse_final_elongation": {
                "mean_pct": float((np.abs(elo_fin - elo_tar) / elo_tar).mean() * 100),
                "max_pct": float((np.abs(elo_fin - elo_tar) / elo_tar).max() * 100),
                "target_mean": float(elo_tar.mean()),
                "actual_mean": float(elo_fin.mean()),
            },
            "coarse_final_flatness": {
                "mean_pct": float((np.abs(fla_fin - fla_tar) / fla_tar).mean() * 100),
                "max_pct": float((np.abs(fla_fin - fla_tar) / fla_tar).max() * 100),
                "target_mean": float(fla_tar.mean()),
                "actual_mean": float(fla_fin.mean()),
            },
            "bare_volume_error_pct": _stats(
                md["bare_volume_error_pct"].to_numpy(dtype=float)
            ),
            "texture_amplitude_mult": _stats(amp),
            "watertight_fraction": float(
                md["is_watertight"].to_numpy(dtype=bool).mean()
            ),
            "form_clipped": int(md["form_clipped"].to_numpy(dtype=bool).sum()),
            "surface_inside_obstacle_ratio": {
                **_stats(ratio),
                "n_over_1": int((ratio > 1.0 + 1e-09).sum()),
                "basis": "LEGACY: mixes poly_verts(world) x body_semi with body-frame radial => false out-of-bounds reports",
                "note": "read `surface_inside_obstacle_ratio_vs_result_hull` (body frame vs body frame)",
            },
            "surface_inside_obstacle_ratio_vs_result_hull": {
                **_stats(ratio_res),
                "n_over_1": int((ratio_res > 1.0 + 1e-09).sum()),
                "n_over_1p000001": int((ratio_res > 1.0 + 1e-06).sum()),
                "basis": "result.npz::hull_verts (body-frame obstacle, origin = body-frame origin) vs delivered r_values (frame depends on the route: carve uses ico_v @ rot, library uses ico_v)",
            },
            "fine_phase_note": "fine particles carry no surface texture; their **cell** metrics are in 'morphology', and the delivered fine aggregate surfaces (when the run has them) are in 'morphology_fine_delivery'",
        }

        def _combined(fine_ach, fine_tar) -> dict:
            acc = {}
            for name, c_ach, c_tar, f_ach, f_tar in (
                ("sphericity", psi_fin, psi_tar, fine_ach[0], fine_tar[0]),
                ("elongation", elo_fin, elo_tar, fine_ach[1], fine_tar[1]),
                ("flatness", fla_fin, fla_tar, fine_ach[2], fine_tar[2]),
            ):
                ach = np.concatenate([c_ach, np.asarray(f_ach, float)])
                tar = np.concatenate([c_tar, np.asarray(f_tar, float)])
                err = np.abs(ach - tar) / tar * 100.0
                acc[name] = {
                    "mean_pct": float(err.mean()),
                    "coarse_mean_pct": float(err[:n_body].mean()),
                    "fine_mean_pct": float(err[n_body:].mean()),
                }
            return acc

        cells = _combined(
            (
                psi[fine_real_idx][fine_valid],
                elo[fine_real_idx][fine_valid],
                fla[fine_real_idx][fine_valid],
            ),
            (
                tgt_psi[n_body:][fine_valid],
                tgt_elo[n_body:][fine_valid],
                tgt_fla[n_body:][fine_valid],
            ),
        )
        legacy_cells = _combined(
            (psi_old[real], elo_old[real], fla_old[real]),
            (tgt_psi[n_body:], tgt_elo[n_body:], tgt_fla[n_body:]),
        )
        combined = cells
        if fine_art is not None:
            ok = fine_art.delivered
            elo_eff, fla_eff, _form_src = _fa.effective_form_ratios(fine_art)
            combined = _combined(
                (fine_art.psi[ok], elo_eff[ok], fla_eff[ok]),
                (
                    fine_art.target_psi[ok],
                    fine_art.target_elongation[ok],
                    fine_art.target_flatness[ok],
                ),
            )
            texture_report["combined_basis"] = (
                f"delivered fine aggregate surfaces (material basis, {int(ok.sum())}/{fine_art.n} delivered)"
            )
        else:
            texture_report["combined_basis"] = "fine Laguerre cells"
            if fine_deliv.get("kind") or fine_deliv.get("guard_failed"):
                texture_report["combined_basis_note"] = fine_deliv.get("note") or {
                    "kind": fine_deliv.get("kind"),
                    "guard_failed": fine_deliv.get("guard_failed"),
                }
        texture_report["combined_mean_error_pct_cells"] = cells
        texture_report["combined_mean_error_pct_cells_legacy"] = legacy_cells
        texture_report["combined_cells_caliber"] = {
            "population": "real fine aggregate cells with a valid Ω′ room",
            "fine_n": int(fine_valid.sum()),
            "fine_excluded_no_room": int(n_real - int(fine_valid.sum())),
            "e_f_ruler": "compute_target_form_ratios / ptp_form_batch",
            "psi_ruler": "CarveTexture.sphericity",
            "note": "the legacy reading used unclipped Laguerre cells + vertex-weighted PCA; that reading is preserved in combined_mean_error_pct_cells_legacy",
        }
        texture_report["combined_mean_error_pct"] = combined
    obstacle_vol = float(obs.volume.sum())
    obstacle_vol_in_domain = float(
        body_volume_in_domain(obs, np.array([[0.0, box]] * 3)).sum()
    )
    omega_prime = float(box**3) - obstacle_vol_in_domain
    report = {
        "n_bodies": int(n_body),
        "n_fine": int(n_fine) - int(is_virt.sum()),
        "n_virtual": int(is_virt.sum()),
        "body_volume_fraction": float(body_bare.sum() / box**3),
        "obstacle_volume_fraction": float(obstacle_vol / box**3),
        "obstacle_volume_mm3": obstacle_vol,
        "obstacle_volume_in_domain_mm3": obstacle_vol_in_domain,
        "omega_prime_volume": omega_prime,
        "fine_particle_volume_fraction_omega_prime": float(
            fine_bare.sum() / omega_prime
        ),
        "volume_error": {
            "rms_rel": float(np.sqrt((((free_v - tgt) / tgt) ** 2).mean())),
            "max_rel": float(np.max(np.abs(free_v - tgt) / tgt)),
            "p95_rel": float(np.percentile(np.abs(free_v - tgt) / tgt, 95)),
            "ledger_rel": float(free_v.sum() / omega_prime - 1.0),
        },
        "psd": psd,
        "morphology": morph,
        "morphology_final_surface": texture_report,
        "morphology_fine_delivery": fine_deliv,
        "film": film_audit,
        "coordination": z_rep,
        "mortar": mortar,
        "phases": _phase_ledger(
            z,
            ids,
            box=box,
            pores=_load_pores(out),
            delivered=fine_deliv,
            bare_table=table,
        ),
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--film",
        type=float,
        default=0.15,
        help="**obstacle scalar clearance**; it is the film-gate threshold only when the film field is off. When `report.json::film_field` exists the film gate is rebound to it (see --film-gate-mm / `_film_gate.py`)",
    )
    ap.add_argument(
        "--film-gate-mm",
        type=float,
        default=None,
        help="explicit film-gate threshold (mm). Default None => resolved from `report.json::film_field` (extra_clearance_um, falling back to reserve_um_median, then to --film); the effective value and its source are written to audit.json::film.enforced_film_basis",
    )
    ap.add_argument("--box", type=float, default=20.0)
    ap.add_argument("--inflate", type=float, default=1.1)
    ap.add_argument(
        "--obstacle-inflate",
        type=float,
        default=1.1,
        help="obstacle = bare ellipsoid x this (T-E surface bound)",
    )
    ap.add_argument(
        "--surface-texture-dir",
        default="",
        help="dir with texture_diagnostics_*.csv + enhanced_packing_*.npz (adds the coarse final-surface channel)",
    )
    ap.add_argument(
        "--volume-checkpoint",
        default="",
        help="stage-2 volume checkpoint (a resumed run does not write it itself; the chain passes it)",
    )
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--fine-workers",
        type=int,
        default=0,
        help="processes for the Ω′ clipped-cell room rebuild; **0 = automatic** (cores − 1, cap 8) and is the default. Per-cell independent => N>1 is **bit-for-bit identical** to serial; `1` = explicit serial (reference behaviour).",
    )
    ap.add_argument(
        "--clipped-form-cache",
        default="",
        help="optional: Ω′ clipped-cell morphology cache (npz, E/F/psi/...); a hit skips the ~10 min room rebuild. By default no cache is read or written (recomputable)",
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = audit(
        Path(a.result),
        Path(a.run),
        Path(a.table),
        out,
        a.film,
        a.box,
        a.inflate,
        a.seed,
        texture_dir=Path(a.surface_texture_dir) if a.surface_texture_dir else None,
        obstacle_inflate=a.obstacle_inflate,
        volume_checkpoint=Path(a.volume_checkpoint) if a.volume_checkpoint else None,
        clipped_form_cache=Path(a.clipped_form_cache) if a.clipped_form_cache else None,
        fine_workers=int(a.fine_workers),
        film_gate_mm=a.film_gate_mm,
    )
    (out / "audit.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
