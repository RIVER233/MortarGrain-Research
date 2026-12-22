from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import glob
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from laguerre_core.free_domain._hull import MorphologyHull
from laguerre_core.geometry.morphology_metrics import (
    compute_surface_covariance,
    compute_target_form_ratios,
)

__all__ = [
    "LIBRARY_ROOT",
    "SURFACE_LIBRARY_ROOT",
    "SYNTHETIC_LIBRARY_ROOT",
    "surface_source_root",
    "is_synthetic_source",
    "synthetic_manifest",
    "LibraryEntry",
    "SurfaceEntry",
    "load_library",
    "load_surface_library",
    "load_prototype_pool",
    "map_to_morphology",
    "map_surface_to_morphology",
    "build_library_hulls",
    "entry_metrics",
    "facet_share",
    "hull_of",
]
LIBRARY_ROOT = PACKAGE_ROOT / "data/ConvexHullLibrary"
SURFACE_LIBRARY_ROOT = PACKAGE_ROOT / "data/Reconstructed/SH_Reconstruct_25"
SYNTHETIC_LIBRARY_ROOT = PACKAGE_ROOT / "data/Synthetic_Library"


def surface_source_root(source: str) -> Path:
    for root in (SURFACE_LIBRARY_ROOT, SYNTHETIC_LIBRARY_ROOT):
        d = root / str(source)
        if d.is_dir():
            return d
    raise FileNotFoundError(
        f"no surface library '{source}' under {SURFACE_LIBRARY_ROOT} or {SYNTHETIC_LIBRARY_ROOT}"
    )


def is_synthetic_source(source: str) -> bool:
    return (SYNTHETIC_LIBRARY_ROOT / str(source)).is_dir()


def synthetic_manifest(source: str) -> dict[str, dict]:
    mp = SYNTHETIC_LIBRARY_ROOT / str(source) / "library_manifest.json"
    if not mp.is_file():
        return {}
    man = json.loads(mp.read_text(encoding="utf-8"))
    return {str(it["name"]): it for it in man.get("items", [])}


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open() as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return (np.asarray(verts, dtype=float), np.asarray(faces, dtype=np.int64))


def facet_share(verts: np.ndarray, faces: np.ndarray) -> float:
    verts = np.asarray(verts, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = (verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]])
    cr = np.cross(v1 - v0, v2 - v0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    plane = np.round(np.column_stack([nrm, (nrm * v0).sum(axis=1)]), 6)
    _, inv = np.unique(plane, axis=0, return_inverse=True)
    tot = np.zeros(int(inv.max()) + 1)
    np.add.at(tot, inv, area)
    return float(tot.max() / max(tot.sum(), 1e-30))


def hull_of(verts: np.ndarray, *, center: bool = True) -> tuple[np.ndarray, np.ndarray]:
    hull = ConvexHull(np.asarray(verts, dtype=float))
    v = np.asarray(hull.points[hull.vertices], dtype=float)
    remap = np.full(len(hull.points), -1, dtype=np.int64)
    remap[hull.vertices] = np.arange(len(v))
    origin = v.mean(axis=0) if bool(center) else np.asarray(verts, float).mean(axis=0)
    if bool(center):
        v = v - origin
    f = remap[np.asarray(hull.simplices, dtype=np.int64)]
    cen = v[f].mean(axis=1) - (np.zeros(3) if bool(center) else origin)
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = (nrm * cen).sum(axis=1) < 0.0
    f[flip] = f[flip][:, ::-1]
    return (v, f)


def entry_metrics(verts: np.ndarray, faces: np.ndarray) -> dict:
    e, f = compute_target_form_ratios(verts, faces)
    hull = ConvexHull(verts)
    vol = float(hull.volume)
    return {
        "elongation": float(e),
        "flatness": float(f),
        "sphericity": float((36.0 * np.pi * vol * vol) ** (1.0 / 3.0) / hull.area),
        "max_facet_share": facet_share(verts, faces),
        "n_vertices": int(len(np.unique(faces))),
        "volume": vol,
        "area": float(hull.area),
    }


@dataclass
class LibraryEntry:
    source: str
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    elongation: float
    flatness: float
    sphericity: float
    max_facet_share: float
    w_sieve_mm: float = float("nan")
    l_ren_mm: float = float("nan")
    r_inscribed_mm: float = float("nan")


def _entry(path: Path) -> LibraryEntry | None:
    verts, faces = _read_obj(path)
    if len(verts) < 6 or len(faces) < 4:
        return None
    v, f = hull_of(verts - verts.mean(axis=0))
    v = v - v.mean(axis=0)
    v = v * (1.0 / float(ConvexHull(v).volume)) ** (1.0 / 3.0)
    v, f = hull_of(v)
    m = entry_metrics(v, f)
    return LibraryEntry(
        source=path.parent.name,
        name=path.stem,
        vertices=v,
        faces=f,
        elongation=m["elongation"],
        flatness=m["flatness"],
        sphericity=m["sphericity"],
        max_facet_share=m["max_facet_share"],
    )


@lru_cache(maxsize=16)
def load_library(
    source: str = "LS-coarse",
    *,
    order: int = 25,
    min_w_sieve: float = 0.0,
    max_w_sieve: float = np.inf,
    limit: int = 0,
) -> tuple[LibraryEntry, ...]:
    import pandas as pd

    root = LIBRARY_ROOT / f"order_{int(order)}" / str(source)
    if not root.is_dir():
        root = surface_source_root(str(source))
    paths = sorted(glob.glob(str(root / "*.obj")))
    if not paths:
        raise FileNotFoundError(f"no hull library at {root}")
    metrics: dict[str, tuple[float, float, float]] = {}
    csvs = sorted(glob.glob(str(root / "*.csv")))
    if csvs:
        df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
        df = df.drop_duplicates("Particle_Name")
        for row in df.itertuples():
            metrics[str(row.Particle_Name)] = (
                float(getattr(row, "W_sieve", np.nan)),
                float(getattr(row, "L_ren", np.nan)),
                float(getattr(row, "r_inscribed", np.nan)),
            )
    out: list[LibraryEntry] = []
    for p in paths:
        w, l_ren, r_in = metrics.get(Path(p).stem, (np.nan,) * 3)
        if np.isfinite(w) and (not float(min_w_sieve) <= w <= float(max_w_sieve)):
            continue
        e = _entry(Path(p))
        if e is None:
            continue
        e.w_sieve_mm, e.l_ren_mm, e.r_inscribed_mm = (w, l_ren, r_in)
        out.append(e)
        if limit and len(out) >= int(limit):
            break
    if not out:
        raise ValueError(f"library {source!r} gave no usable entry")
    return tuple(out)


def _scaled_to(points: np.ndarray, volume: float) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    p = p - p.mean(axis=0)
    return p * (float(volume) / float(ConvexHull(p).volume)) ** (1.0 / 3.0)


def _rel_extents(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    e, f = compute_target_form_ratios(verts, faces)
    return np.array([1.0, 1.0 / max(e, 1e-09), 1.0 / max(e * f, 1e-09)])


def load_prototype_pool(
    source: str = "LS-coarse",
    *,
    subdiv: int = 3,
    limit: int = 0,
    calibration_only: bool = True,
    sieve_range: tuple[float, float] | None = None,
    csv_path: str | None = None,
) -> tuple[SurfaceEntry, ...]:
    if not calibration_only:
        return load_surface_library(str(source), subdiv=int(subdiv), limit=int(limit))
    if is_synthetic_source(str(source)):
        entries = load_surface_library(
            str(source), subdiv=int(subdiv), limit=int(limit)
        )
        if sieve_range is not None:
            man = synthetic_manifest(str(source))
            lo, hi = (float(sieve_range[0]), float(sieve_range[1]))
            entries = tuple(
                (
                    e
                    for e in entries
                    if e.name in man and lo <= 2.0 * float(man[e.name]["r_eq_mm"]) < hi
                )
            )
        if not entries:
            raise ValueError(
                f"prototype pool is empty: synthetic {source} has no candidate in sieve_range={sieve_range}"
            )
        return entries
    from laguerre_core.free_domain._calibration_split import prototype_names

    allowed = frozenset(prototype_names(sieve_range=sieve_range, csv_path=csv_path))
    keep = load_surface_library(
        str(source), subdiv=int(subdiv), limit=int(limit), names=allowed
    )
    if not keep:
        raise ValueError(
            f"prototype pool is empty: no particle of {source} falls in the R1 calibration subset (sieve_range={sieve_range}). **Falling back to the full library is not allowed** — that would ingest holdout particles."
        )
    return keep


def map_to_morphology(
    entry: LibraryEntry,
    volume: float,
    elongation: float,
    flatness: float,
    *,
    iters: int = 8,
    tol: float = 0.0002,
) -> tuple[np.ndarray, np.ndarray]:
    e = max(float(elongation), 1.0)
    f = max(float(flatness), 1.0)
    tau = np.array([1.0, 1.0 / e, 1.0 / (e * f)])
    v, fc = hull_of(entry.vertices)
    rel = _rel_extents(v, fc)
    for _ in range(max(int(iters), 1)):
        axes = np.linalg.eigh(compute_surface_covariance(v, fc))[1][:, ::-1]
        v = _scaled_to(v @ axes * (tau / rel)[None, :] @ axes.T, float(volume))
        v, fc = hull_of(v)
        rel = _rel_extents(v, fc)
        if float(np.abs(rel / tau - 1.0).max()) <= float(tol):
            break
    return hull_of(_scaled_to(v, float(volume)))


@dataclass
class SurfaceEntry:
    source: str
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    elongation: float
    flatness: float
    sphericity: float


@lru_cache(maxsize=16)
def load_surface_library(
    source: str = "LS-coarse",
    *,
    subdiv: int = 3,
    limit: int = 0,
    names: frozenset[str] | None = None,
) -> tuple[SurfaceEntry, ...]:
    from laguerre_core.free_domain._carve import icosphere
    from laguerre_core.free_domain._polytope import mesh_area, mesh_volume
    from laguerre_core.free_domain._surface_spectrum import radial_from_mesh

    root = surface_source_root(str(source))
    paths = sorted(glob.glob(str(root / "*.obj")))
    if not paths:
        raise FileNotFoundError(f"no surface library at {root}")
    dirs, faces = icosphere(int(subdiv))
    origin = np.zeros(3)
    out: list[SurfaceEntry] = []
    for p in paths:
        if names is not None and Path(p).stem not in names:
            continue
        v, f = _read_obj(Path(p))
        if len(v) < 6 or len(f) < 4:
            continue
        v = v - v.mean(axis=0)
        r = radial_from_mesh(dirs, v, f, origin)
        if not np.isfinite(r).all() or np.any(r <= 0.0):
            continue
        vv = r[:, None] * dirs
        e, fl = compute_target_form_ratios(vv, faces)
        _vol = abs(float(mesh_volume(vv, faces)))
        _area = float(mesh_area(vv, faces))
        out.append(
            SurfaceEntry(
                source=Path(p).parent.name,
                name=Path(p).stem,
                vertices=vv,
                faces=faces,
                elongation=float(e),
                flatness=float(fl),
                sphericity=float(
                    (36.0 * np.pi * _vol * _vol) ** (1.0 / 3.0) / max(_area, 1e-30)
                ),
            )
        )
        if limit and len(out) >= int(limit):
            break
    if not out:
        raise ValueError(f"surface library {source!r} gave no usable entry")
    return tuple(out)


def _scaled_surface(verts: np.ndarray, faces: np.ndarray, volume: float) -> np.ndarray:
    from laguerre_core.free_domain._polytope import mesh_volume

    v = np.asarray(verts, dtype=float)
    v = v - v.mean(axis=0)
    vol = abs(float(mesh_volume(v, np.asarray(faces, dtype=np.int64))))
    if not np.isfinite(vol) or vol <= 0.0:
        raise ValueError("degenerate closed mesh: enclosed volume is not positive")
    return v * (float(volume) / vol) ** (1.0 / 3.0)


def _canonical_frame(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=float)
    cov = compute_surface_covariance(v, np.asarray(faces, dtype=np.int64))
    axes = np.linalg.eigh(cov)[1][:, ::-1]
    v = v @ axes
    ext = v.max(axis=0) - v.min(axis=0)
    v = v[:, np.argsort(-ext)]
    for k in range(3):
        if float((v[:, k] ** 3).mean()) < 0.0:
            v[:, k] = -v[:, k]
    return v


def map_surface_to_morphology(
    verts: np.ndarray,
    faces: np.ndarray,
    volume: float,
    elongation: float,
    flatness: float,
    *,
    iters: int = 8,
    tol: float = 0.0002,
) -> tuple[np.ndarray, np.ndarray]:
    e = max(float(elongation), 1.0)
    f = max(float(flatness), 1.0)
    tau = np.array([1.0, 1.0 / e, 1.0 / (e * f)])
    fc = np.asarray(faces, dtype=np.int64)
    v = np.asarray(verts, dtype=float)
    v = v - v.mean(axis=0)
    rel = _rel_extents(v, fc)
    for _ in range(max(int(iters), 1)):
        axes = np.linalg.eigh(compute_surface_covariance(v, fc))[1][:, ::-1]
        v = _scaled_surface(v @ axes * (tau / rel)[None, :] @ axes.T, fc, float(volume))
        rel = _rel_extents(v, fc)
        if float(np.abs(rel / tau - 1.0).max()) <= float(tol):
            break
    return (_scaled_surface(_canonical_frame(v, fc), fc, float(volume)), fc)


SYNTHETIC_LIBRARY_ROOT = Path("data/Synthetic_Library")


def load_synthetic_library(
    library_dir: str | Path, *, limit: int = 0
) -> tuple[LibraryEntry, ...]:
    root = Path(library_dir)
    if not root.is_absolute():
        root = PACKAGE_ROOT / root
    man = json.loads((root / "library_manifest.json").read_text(encoding="utf-8"))
    out: list[LibraryEntry] = []
    for it in man["items"]:
        obj = root / f"{it['name']}.obj"
        if not obj.exists():
            continue
        verts, faces = _read_obj(obj)
        if len(verts) < 6 or len(faces) < 4:
            continue
        v, f = hull_of(verts - verts.mean(axis=0))
        v = v * (1.0 / float(ConvexHull(v).volume)) ** (1.0 / 3.0)
        v, f = hull_of(v)
        m = entry_metrics(v, f)
        out.append(
            LibraryEntry(
                source=str(root.name),
                name=str(it["name"]),
                vertices=v,
                faces=f,
                elongation=m["elongation"],
                flatness=m["flatness"],
                sphericity=m["sphericity"],
                max_facet_share=m["max_facet_share"],
            )
        )
        if int(limit) > 0 and len(out) >= int(limit):
            break
    if not out:
        raise FileNotFoundError(
            f"{root}: synthetic library is empty or manifest/OBJ files are missing"
        )
    return tuple(out)


@lru_cache(maxsize=8)
def _cached_synthetic_library(
    library_dir: str, limit: int = 0
) -> tuple[LibraryEntry, ...]:
    return load_synthetic_library(library_dir, limit=limit)


def build_synth_hulls(
    volumes,
    elongations,
    flatnesses,
    *,
    sphericities=None,
    psi_weight: float = 4.0,
    library_dir: str | Path = SYNTHETIC_LIBRARY_ROOT
    / "Voronoi_Affine_Faceted_Coarse_v3",
    seed: int = 0,
    n_candidates: int = 8,
    diversity: float = 0.02,
    envelope_ratio: float = 1.1,
) -> list[MorphologyHull]:
    entries = _cached_synthetic_library(str(library_dir))
    return _build_hulls_from_entries(
        entries,
        volumes,
        elongations,
        flatnesses,
        sphericities=sphericities,
        psi_weight=psi_weight,
        seed=seed,
        n_candidates=n_candidates,
        diversity=diversity,
        envelope_ratio=envelope_ratio,
        source_tag=f"synth:{Path(library_dir).name}",
    )


def _build_hulls_from_entries(
    entries,
    volumes,
    elongations,
    flatnesses,
    *,
    sphericities=None,
    psi_weight: float = 1.0,
    seed: int = 0,
    n_candidates: int = 8,
    diversity: float = 0.02,
    envelope_ratio: float = 1.1,
    source_tag: str = "library",
) -> list[MorphologyHull]:
    from laguerre_core.surface_texture._body_envelope import body_semi_axes

    lib = list(entries)
    ext = np.array([[e.elongation, e.flatness] for e in lib], dtype=float)
    log_ext = np.log(np.maximum(ext, 1e-09))
    psi_lib = np.array([float(e.sphericity) for e in lib], dtype=float)
    psi_tgt = None if sphericities is None else np.asarray(sphericities, dtype=float)
    used = np.zeros(len(lib), dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    hulls: list[MorphologyHull] = []
    for idx, (v_target, e, f) in enumerate(
        zip(volumes, elongations, flatnesses, strict=False)
    ):
        tgt = np.log(np.array([max(float(e), 1.0), max(float(f), 1.0)]))
        cost = np.abs(log_ext - tgt[None, :]).sum(axis=1) + float(diversity) * used
        if psi_tgt is not None and idx < len(psi_tgt) and np.isfinite(psi_tgt[idx]):
            cost = cost + float(psi_weight) * np.abs(psi_lib - float(psi_tgt[idx]))
        cand = np.argsort(cost, kind="stable")[: max(1, int(n_candidates))]
        pick = int(cand[int(rng.integers(len(cand)))])
        ent = lib[pick]
        used[pick] += 1
        verts, faces = map_to_morphology(ent, float(v_target), float(e), float(f))
        hull = ConvexHull(verts)
        vol, area = (float(hull.volume), float(hull.area))
        psi = float((36.0 * np.pi * vol * vol) ** (1.0 / 3.0) / area)
        elo_c, fla_c = compute_target_form_ratios(verts, faces)
        semi = body_semi_axes(vol, float(e), float(f))
        ratio = float(np.max(np.linalg.norm(verts / semi[None, :], axis=1)))
        hulls.append(
            MorphologyHull(
                vertices=verts,
                faces=np.asarray(faces, dtype=np.int64),
                volume=vol,
                area=area,
                sphericity=psi,
                elongation=float(elo_c),
                flatness=float(fla_c),
                envelope_ratio_required=ratio,
                reached=True,
                feasible=bool(ratio <= float(envelope_ratio) + 1e-09),
                n_vertices=int(len(verts)),
                amplitude=0.0,
                target={
                    "volume": float(v_target),
                    "elongation": float(e),
                    "flatness": float(f),
                    "sphericity_target": float(psi_tgt[idx])
                    if psi_tgt is not None
                    and idx < len(psi_tgt)
                    and np.isfinite(psi_tgt[idx])
                    else float("nan"),
                    "source": source_tag,
                    "library_entry": ent.name,
                    "library_n_vertices": int(len(ent.vertices)),
                    "library_max_facet_share": float(facet_share(verts, faces)),
                    "library_sphericity": float(ent.sphericity),
                    "library_elongation": float(ent.elongation),
                    "library_flatness": float(ent.flatness),
                    "envelope_ratio": float(envelope_ratio),
                },
            )
        )
    return hulls


def build_library_hulls(
    volumes,
    elongations,
    flatnesses,
    *,
    source: str = "LS-coarse",
    seed: int = 0,
    n_candidates: int = 8,
    diversity: float = 0.02,
    min_w_sieve: float = 0.0,
    max_w_sieve: float = np.inf,
    limit: int = 0,
    envelope_ratio: float = 1.1,
) -> list[MorphologyHull]:
    lib = load_library(
        str(source),
        min_w_sieve=float(min_w_sieve),
        max_w_sieve=float(max_w_sieve),
        limit=int(limit),
    )
    return _build_hulls_from_entries(
        lib,
        volumes,
        elongations,
        flatnesses,
        seed=seed,
        n_candidates=n_candidates,
        diversity=diversity,
        envelope_ratio=envelope_ratio,
        source_tag=f"library:{source}",
    )
