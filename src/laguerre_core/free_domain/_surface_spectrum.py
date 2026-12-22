from __future__ import annotations
from laguerre_core.paths import PACKAGE_ROOT
import dataclasses
import json
import multiprocessing as mp
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from laguerre_core.free_domain._hull import MorphologyHull
from laguerre_core.free_domain._polytope import mesh_area, mesh_volume
from laguerre_core.free_domain._shape_library import facet_share, hull_of
from laguerre_core.geometry.morphology_metrics import (
    compute_surface_covariance,
    compute_target_form_ratios,
)

__all__ = [
    "LIBRARY_ROOT",
    "SCHEMA_VERSION",
    "SURFACE_BASIS_L_MAX",
    "SPECTRUM_BIN_EDGES",
    "SPECTRUM_BIN_LABELS",
    "SpectrumCell",
    "SpectrumParticle",
    "SurfaceSpectrumGenerator",
    "SurfaceSpectrumRegistry",
    "build_spectrum_hulls",
    "map_surface_to_morphology",
    "max_l_for_dirs",
    "mesh_metrics",
    "radial_from_mesh",
    "real_sh_basis",
    "spectrum_size_bin_of",
    "spectrum_statistics",
    "spectrum_texture",
]
SCHEMA_VERSION = 1
SURFACE_BASIS_L_MAX = 25
LIBRARY_ROOT = PACKAGE_ROOT / "data" / "Processed" / "Shape_Spectrum_Library_25"
SPECTRUM_BIN_EDGES = (0.0, 1.18, 2.36, 4.75, 9.5, 16.0, 19.0, 26.5, 100.0)
SPECTRUM_BIN_LABELS = (
    "0-1.18mm",
    "1.18-2.36mm",
    "2.36-4.75mm",
    "4.75-9.5mm",
    "9.5-16mm",
    "16-19mm",
    "19-26.5mm",
    ">26.5mm",
)


def spectrum_size_bin_of(diameter_mm) -> np.ndarray:
    edges = np.asarray(SPECTRUM_BIN_EDGES, dtype=float)
    d = np.asarray(diameter_mm, dtype=float)
    idx = np.searchsorted(edges, d, side="right") - 1
    out = np.full(d.shape, None, dtype=object)
    ok = np.isfinite(d) & (idx >= 0) & (idx < len(SPECTRUM_BIN_LABELS))
    idx_c = np.clip(idx, 0, len(SPECTRUM_BIN_LABELS) - 1)
    labels = np.asarray(SPECTRUM_BIN_LABELS, dtype=object)
    out[ok] = labels[idx_c[ok]]
    return out


def real_sh_basis(
    dirs: np.ndarray, l_max: int = SURFACE_BASIS_L_MAX
) -> tuple[np.ndarray, np.ndarray]:
    from scipy.special import sph_harm_y

    u = np.asarray(dirs, dtype=float)
    ang = np.arccos(np.clip(u[:, 2], -1.0, 1.0))
    azi = np.arctan2(u[:, 1], u[:, 0])
    cols, ls = ([], [])
    for ell in range(0, int(l_max) + 1):
        for m in range(-ell, ell + 1):
            y = sph_harm_y(ell, m, ang, azi)
            cols.append(np.sqrt(2.0) * (y.real if m > 0 else y.imag) if m else y.real)
            ls.append(ell)
    return (np.stack(cols, axis=1), np.array(ls, dtype=np.int64))


def max_l_for_dirs(n_dirs: int) -> int:
    return int(np.floor(np.sqrt(max(int(n_dirs), 4))) - 1)


def _random_rotation(rng: np.random.Generator, max_deg: float = 180.0) -> np.ndarray:
    if float(max_deg) >= 180.0:
        q, r = np.linalg.qr(rng.standard_normal((3, 3)))
        q = q * np.sign(np.diag(r))[None, :]
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1.0
        return q
    axis = rng.standard_normal(3)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    ang = np.deg2rad(float(rng.uniform(0.0, float(max_deg))))
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    return np.eye(3) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def radial_from_mesh(
    dirs: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    chunk: int = 96,
) -> np.ndarray:
    best = _ray_hits(dirs, verts, faces, origin, chunk=int(chunk), dtype=np.float32)
    miss = ~np.isfinite(best)
    if np.any(miss):
        best[miss] = _ray_hits(
            dirs[miss], verts, faces, origin, chunk=int(chunk), dtype=np.float64
        )
    return best


def _ray_hits(
    dirs: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    *,
    chunk: int,
    dtype,
) -> np.ndarray:
    a = (verts[faces[:, 0]] - origin).astype(dtype)
    e1 = (verts[faces[:, 1]] - verts[faces[:, 0]]).astype(dtype)
    e2 = (verts[faces[:, 2]] - verts[faces[:, 0]]).astype(dtype)
    best = np.full(len(dirs), np.inf)
    for s in range(0, len(dirs), int(chunk)):
        dd = np.asarray(dirs[s : s + chunk], dtype)
        pv = np.cross(dd[:, None, :], e2[None, :, :])
        det = np.einsum("fk,dfk->df", e1, pv)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = -a[None, :, :]
        u = np.einsum("dfk,dfk->df", tv, pv) * inv
        qv = np.cross(tv, e1[None, :, :])
        vv = np.einsum("dk,dfk->df", dd, qv) * inv
        t = np.einsum("fk,dfk->df", e2, qv) * inv
        hit = ok & (u >= -1e-06) & (vv >= -1e-06) & (u + vv <= 1 + 1e-06) & (t > 1e-06)
        best[s : s + chunk] = np.where(hit, t, np.inf).min(axis=1)
    return best


def mesh_metrics(
    verts: np.ndarray, faces: np.ndarray, *, reference_volume: float | None = None
) -> dict:
    verts = np.asarray(verts, float)
    faces = np.asarray(faces, np.int64)
    enc = float(mesh_volume(verts, faces))
    cr = np.cross(
        verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]
    )
    area = 0.5 * float(np.linalg.norm(cr, axis=1).sum())
    hv, hf = hull_of(verts)
    hv_vol = float(mesh_volume(hv, hf))
    out = {
        "psi": float((36 * np.pi * enc**2) ** (1 / 3) / max(area, 1e-30)),
        "v_hull": hv_vol / max(enc, 1e-30),
        "facet_share": float(facet_share(hv, hf)),
        "enclosed_volume": enc,
    }
    if reference_volume:
        out["v_hull_native"] = hv_vol / float(reference_volume)
        out["enc_over_native"] = enc / float(reference_volume)
    return out


def map_surface_to_morphology(
    verts: np.ndarray,
    faces: np.ndarray,
    volume: float,
    elongation: float,
    flatness: float,
    *,
    iters: int = 6,
    tol: float = 0.0002,
) -> tuple[np.ndarray, np.ndarray]:
    e, f = (max(float(elongation), 1.0), max(float(flatness), 1.0))
    tau = np.array([1.0, 1.0 / e, 1.0 / (e * f)])
    fc = np.asarray(faces, np.int64)
    v = np.asarray(verts, float)
    v = v - v.mean(axis=0)

    def _normalise(p: np.ndarray) -> np.ndarray:
        return p * (float(volume) / float(mesh_volume(p, fc))) ** (1.0 / 3.0)

    def _rel(p: np.ndarray) -> np.ndarray:
        e_c, f_c = compute_target_form_ratios(p, fc)
        return np.array([1.0, 1.0 / max(e_c, 1e-09), 1.0 / max(e_c * f_c, 1e-09)])

    v = _normalise(v)
    rel = _rel(v)
    for _ in range(max(int(iters), 1)):
        axes = np.linalg.eigh(compute_surface_covariance(v, fc))[1][:, ::-1]
        v = _normalise(v @ axes * (tau / rel)[None, :])
        rel = _rel(v)
        if float(np.abs(rel / tau - 1.0).max()) <= float(tol):
            break
    return (v, fc)


@lru_cache(maxsize=24)
def spectrum_texture(subdiv: int, l_max: int = SURFACE_BASIS_L_MAX):
    from laguerre_core.free_domain._carve import CarveTexture

    return CarveTexture(int(subdiv), l_min=2, l_max=int(l_max), alpha=0.5)


def spectrum_statistics(
    coeffs: np.ndarray,
    ls: np.ndarray,
    psi: np.ndarray,
    l_max: int = SURFACE_BASIS_L_MAX,
) -> dict:
    coeffs = np.atleast_2d(np.asarray(coeffs, float))
    psi = np.asarray(psi, float)
    levels = list(range(2, int(l_max) + 1))
    pow_l = np.array([np.sum(coeffs[:, ls == ell] ** 2, axis=1) for ell in levels])
    total = np.maximum(pow_l.sum(axis=0), 1e-30)
    amp = np.sqrt(total)
    amp_hi = np.sqrt(
        np.maximum(
            np.sum(
                [
                    np.sum(coeffs[:, ls == ell] ** 2, axis=1)
                    for ell in levels
                    if ell >= 3
                ],
                axis=0,
            ),
            0.0,
        )
    )
    p_shape = pow_l.sum(axis=1) / total.sum()
    p_std = np.array(
        [
            float(pow_l[i].std() / max(float(pow_l[i].mean()), 1e-30))
            for i in range(len(levels))
        ]
    )
    kurt = np.array(
        [
            float(
                (
                    (
                        coeffs[:, ls == ell]
                        / max(float(coeffs[:, ls == ell].std()), 1e-12)
                    )
                    ** 4
                ).mean()
            )
            for ell in levels
        ]
    )
    if len(psi) > 2 and float(psi.std()) > 1e-09:
        slope, intercept = (float(x) for x in np.polyfit(psi, amp, 1))
        corr = float(np.corrcoef(amp, psi)[0, 1])
        corr_hi = float(np.corrcoef(amp_hi, psi)[0, 1])
    else:
        slope, intercept, corr, corr_hi = (0.0, float(amp.mean()), 0.0, 0.0)
    resid = amp - (intercept + slope * psi)
    active = [
        float(
            (
                np.abs(coeffs[:, ls == ell])
                > 3.0 * np.median(np.abs(coeffs[:, ls == ell]))
            ).mean()
        )
        for ell in levels
        if ell >= 3
    ]
    return {
        "levels": levels,
        "pow_l": pow_l,
        "amp": amp,
        "amp_hi": amp_hi,
        "p_shape": p_shape,
        "p_shape_std": p_std,
        "kurtosis": kurt,
        "amp_slope": float(slope),
        "amp_intercept": float(intercept),
        "amp_resid_std": float(resid.std()),
        "corr_amp_psi": corr,
        "corr_amp_hi_psi": corr_hi,
        "sparsity": float(np.mean(active)) if active else 0.0,
    }


@dataclass(frozen=True)
class SpectrumCell:
    key: str
    source: str
    size_bin: str
    level: str
    n_proto: int
    coeffs: np.ndarray
    psi: np.ndarray
    amp: np.ndarray
    elongation: np.ndarray
    flatness: np.ndarray
    names: tuple[str, ...]
    p_shape: np.ndarray
    p_shape_std: np.ndarray
    kurtosis: np.ndarray
    levels: np.ndarray
    amp_slope: float
    amp_intercept: float
    amp_resid_std: float
    corr_amp_psi: float
    sparsity: float
    envelope: dict[str, tuple[float, float]] = field(default_factory=dict)
    rung: str = "exact"
    proto_source: tuple[str, ...] = ()
    proto_r_eq: np.ndarray = field(default_factory=lambda: np.zeros(0))
    proto_facet_share: np.ndarray = field(default_factory=lambda: np.zeros(0))
    proto_v_hull_ratio: np.ndarray = field(default_factory=lambda: np.zeros(0))
    proto_texture_sigma: np.ndarray = field(default_factory=lambda: np.zeros(0))
    proto_hull_psi: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def source_of(self, index: int) -> str:
        return self.proto_source[index] if self.proto_source else self.source

    def sigma_for_psi(self, psi: float) -> float:
        x = np.asarray(self.psi, float)
        y = np.asarray(self.proto_texture_sigma, float)
        ok = np.isfinite(y) & np.isfinite(x)
        if ok.sum() < 4 or float(x[ok].std()) < 1e-09:
            return float(np.nanmedian(y)) if ok.any() else float("nan")
        slope, intercept = np.polyfit(x[ok], y[ok], 1)
        return float(intercept + slope * float(psi))

    @property
    def texture_sigma_rel(self) -> float:
        return (
            float(np.median(self.proto_texture_sigma))
            if len(self.proto_texture_sigma)
            else float("nan")
        )

    @property
    def facet_share_median(self) -> float:
        return (
            float(np.median(self.proto_facet_share))
            if len(self.proto_facet_share)
            else float("nan")
        )

    @property
    def v_hull_ratio_median(self) -> float:
        return (
            float(np.median(self.proto_v_hull_ratio))
            if len(self.proto_v_hull_ratio)
            else float("nan")
        )

    def volume_of(self, index: int, *, fallback_mm: float = 4.0) -> float:
        r = (
            float(self.proto_r_eq[index])
            if len(self.proto_r_eq) > index
            else float(fallback_mm) / 2.0
        )
        if not np.isfinite(r) or r <= 0:
            r = float(fallback_mm) / 2.0
        return float(4.0 / 3.0 * np.pi * r**3)

    def summary(self) -> dict:
        return {
            "key": self.key,
            "source": self.source,
            "size_bin": self.size_bin,
            "level": self.level,
            "rung": self.rung,
            "n_proto": int(self.n_proto),
            "psi_min": float(self.psi.min()),
            "psi_median": float(np.median(self.psi)),
            "psi_max": float(self.psi.max()),
            "corr_amp_psi": float(self.corr_amp_psi),
            "sparsity": float(self.sparsity),
            "kurtosis_median": float(np.median(self.kurtosis[self.levels >= 3])),
            "facet_share_real_median": self.facet_share_median,
            "texture_sigma_real_median": self.texture_sigma_rel,
            "v_hull_ratio_real_median": self.v_hull_ratio_median,
            "envelope": {
                k: [float(v[0]), float(v[1])] for k, v in self.envelope.items()
            },
        }


class SurfaceSpectrumRegistry:
    def __init__(
        self,
        cells: dict[str, SpectrumCell],
        *,
        l_max: int = SURFACE_BASIS_L_MAX,
        ls: np.ndarray | None = None,
        source_path: Path | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.cells = dict(cells)
        self.l_max = int(l_max)
        self.ls = np.asarray(ls if ls is not None else np.array([], dtype=np.int64))
        self.source_path = source_path
        self.metadata = dict(metadata or {})

    @staticmethod
    def cell_key(source: str, size_bin: str | None = None) -> str:
        return f"{source}|{size_bin}" if size_bin else str(source)

    @classmethod
    def load(cls, path: str | Path | None = None) -> SurfaceSpectrumRegistry:
        target = Path(path) if path is not None else LIBRARY_ROOT / "registry.npz"
        if target.is_dir():
            target = target / "registry.npz"
        if not target.exists():
            raise FileNotFoundError(
                f"no shape-spectrum registry at {target}; build it with laguerre_core.chain.build_shape_spectrum_registry"
            )
        with np.load(target, allow_pickle=False) as data:
            schema = int(np.asarray(data["schema_version"]).reshape(-1)[0])
            if schema != SCHEMA_VERSION:
                raise ValueError(f"registry schema {schema} != {SCHEMA_VERSION}")
            ls = np.asarray(data["ls"], np.int64)
            coeffs = np.asarray(data["coeffs"], np.float64)
            meta = json.loads(str(np.asarray(data["cells"]).reshape(-1)[0]))
            protos = json.loads(str(np.asarray(data["prototypes"]).reshape(-1)[0]))
            payload = json.loads(str(np.asarray(data["metadata"]).reshape(-1)[0]))
        cells: dict[str, SpectrumCell] = {}
        for entry in meta:
            i0, i1 = (int(entry["i0"]), int(entry["i1"]))
            rows = protos[i0:i1]
            cells[entry["key"]] = SpectrumCell(
                key=entry["key"],
                source=entry["source"],
                size_bin=entry["size_bin"],
                level=entry.get("level", "source+bin"),
                n_proto=i1 - i0,
                rung=entry.get("rung", "exact"),
                coeffs=coeffs[i0:i1],
                psi=np.array([r["psi_grid"] for r in rows], float),
                amp=np.array([r["amp"] for r in rows], float),
                elongation=np.array([r["elongation"] for r in rows], float),
                flatness=np.array([r["flatness"] for r in rows], float),
                names=tuple((str(r["name"]) for r in rows)),
                proto_source=tuple(
                    (str(r.get("source", entry["source"])) for r in rows)
                ),
                proto_r_eq=np.array([float(r.get("r_eq_mm", np.nan)) for r in rows]),
                proto_facet_share=np.array(
                    [float(r.get("facet_share", np.nan)) for r in rows]
                ),
                proto_v_hull_ratio=np.array(
                    [float(r.get("v_hull_ratio", np.nan)) for r in rows]
                ),
                proto_texture_sigma=np.array(
                    [float(r.get("texture_sigma", np.nan)) for r in rows]
                ),
                proto_hull_psi=np.array(
                    [float(r.get("hull_psi", np.nan)) for r in rows]
                ),
                p_shape=np.asarray(entry["p_shape"], float),
                p_shape_std=np.asarray(entry["p_shape_std"], float),
                kurtosis=np.asarray(entry["kurtosis"], float),
                levels=np.asarray(entry["levels"], np.int64),
                amp_slope=float(entry["amp_slope"]),
                amp_intercept=float(entry["amp_intercept"]),
                amp_resid_std=float(entry["amp_resid_std"]),
                corr_amp_psi=float(entry["corr_amp_psi"]),
                sparsity=float(entry.get("sparsity", 0.0)),
                envelope={
                    k: (float(v[0]), float(v[1]))
                    for k, v in entry.get("envelope", {}).items()
                },
            )
        return cls(
            cells,
            l_max=int(payload.get("l_max", SURFACE_BASIS_L_MAX)),
            ls=ls,
            source_path=target,
            metadata=payload,
        )

    def save(self, path: str | Path, *, metadata: dict | None = None) -> Path:
        target = Path(path)
        if target.is_dir() or target.suffix == "":
            target = target / "registry.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        meta, rows = ([], [])
        for cell in self.cells.values():
            i0 = len(rows)
            for j in range(cell.n_proto):
                rows.append(
                    {
                        "name": cell.names[j],
                        "source": cell.source_of(j),
                        "psi_grid": float(cell.psi[j]),
                        "amp": float(cell.amp[j]),
                        "elongation": float(cell.elongation[j]),
                        "flatness": float(cell.flatness[j]),
                        "r_eq_mm": float(cell.proto_r_eq[j])
                        if len(cell.proto_r_eq) > j
                        else None,
                        "facet_share": float(cell.proto_facet_share[j])
                        if len(cell.proto_facet_share) > j
                        else None,
                        "v_hull_ratio": float(cell.proto_v_hull_ratio[j])
                        if len(cell.proto_v_hull_ratio) > j
                        else None,
                        "texture_sigma": float(cell.proto_texture_sigma[j])
                        if len(cell.proto_texture_sigma) > j
                        else None,
                    }
                )
            meta.append(
                {
                    "key": cell.key,
                    "source": cell.source,
                    "size_bin": cell.size_bin,
                    "level": cell.level,
                    "rung": cell.rung,
                    "i0": i0,
                    "i1": len(rows),
                    "p_shape": [float(x) for x in cell.p_shape],
                    "p_shape_std": [float(x) for x in cell.p_shape_std],
                    "kurtosis": [float(x) for x in cell.kurtosis],
                    "levels": [int(x) for x in cell.levels],
                    "amp_slope": float(cell.amp_slope),
                    "amp_intercept": float(cell.amp_intercept),
                    "amp_resid_std": float(cell.amp_resid_std),
                    "corr_amp_psi": float(cell.corr_amp_psi),
                    "sparsity": float(cell.sparsity),
                    "envelope": {
                        k: [float(v[0]), float(v[1])] for k, v in cell.envelope.items()
                    },
                }
            )
        coeffs = (
            np.vstack([c.coeffs for c in self.cells.values()])
            if self.cells
            else np.zeros((0, len(self.ls)))
        )
        payload = {"l_max": self.l_max, **self.metadata, **(metadata or {})}
        np.savez_compressed(
            target,
            schema_version=np.int64(SCHEMA_VERSION),
            ls=self.ls.astype(np.int64),
            coeffs=np.asarray(coeffs, np.float32),
            cells=np.array([json.dumps(meta)]),
            prototypes=np.array([json.dumps(rows)]),
            metadata=np.array([json.dumps(payload, ensure_ascii=False, default=str)]),
        )
        return target

    def resolve(
        self,
        source: str,
        size_bin: str | None = None,
        *,
        min_proto: int = 6,
        bin_before_source: bool = True,
    ) -> SpectrumCell:
        rungs: list[tuple[str, str]] = []
        if size_bin:
            rungs.append((self.cell_key(source, size_bin), "source+bin"))
            if bin_before_source:
                rungs.append((self.cell_key("__crushed__", size_bin), "crushed+bin"))
        rungs.append((self.cell_key(source, None), "source"))
        if size_bin and (not bin_before_source):
            rungs.append((self.cell_key("__crushed__", size_bin), "crushed+bin"))
        rungs += [
            (self.cell_key("__crushed__", None), "crushed"),
            (self.cell_key("__all__", None), "all"),
        ]
        for key, rung in rungs:
            cell = self.cells.get(key)
            if cell is not None and cell.n_proto >= int(min_proto):
                return (
                    cell if cell.rung == rung else dataclasses.replace(cell, rung=rung)
                )
        raise KeyError(
            f"no spectrum cell for source={source!r} size_bin={size_bin!r} (available: {len(self.cells)} cells)"
        )

    def cell_table(self) -> list[dict]:
        return [c.summary() for c in self.cells.values()]

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.cells.values()})


@dataclass(frozen=True)
class SpectrumParticle:
    cell_key: str
    rung: str
    mode: str
    prototype: str | None
    subdiv: int
    dirs: np.ndarray
    faces: np.ndarray
    radii: np.ndarray
    volume: float
    area: float
    psi: float
    elongation: float
    flatness: float
    amp_mult: float
    hull_vertices: np.ndarray
    hull_faces: np.ndarray
    hull_volume_ratio: float
    surface_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))
    report: dict = field(default_factory=dict)

    @property
    def vertices(self) -> np.ndarray:
        return self.radii[:, None] * self.dirs + self.surface_offset

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    def hull(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.hull_vertices, self.hull_faces)


class SurfaceSpectrumGenerator:
    def __init__(
        self,
        registry: SurfaceSpectrumRegistry,
        *,
        source: str,
        size_bin: str | None = None,
        subdiv: int = 3,
        mode: str = "prototype",
        seed: int = 0,
        n_candidates: int = 6,
        diversity: float = 0.02,
        l_max: int | None = None,
        facet_n_vertex: int | None = None,
        legacy_sh_lever: bool = False,
        texture_rotation_deg: float = 180.0,
        texture_same_donor: bool = False,
        donor_rotation_deg: float = 0.0,
        psi_weight: float = 0.0,
        hull_psi_weight: float = 0.0,
        donor_level: str = "cell",
    ) -> None:
        if mode not in ("prototype", "facet", "texture"):
            raise ValueError(
                f"mode must be 'prototype', 'facet' or 'texture', got {mode!r}"
            )
        self.registry = registry
        self.cell = registry.resolve(source, size_bin)
        self.source, self.size_bin = (str(source), size_bin)
        self.subdiv = int(subdiv)
        self.mode = str(mode)
        self.n_candidates = int(n_candidates)
        self.diversity = float(diversity)
        self.facet_n_vertex = None if facet_n_vertex is None else int(facet_n_vertex)
        self.legacy_sh_lever = bool(legacy_sh_lever)
        self.texture_rotation_deg = float(texture_rotation_deg)
        self.texture_same_donor = bool(texture_same_donor)
        self.donor_rotation_deg = float(donor_rotation_deg)
        self.psi_weight = float(psi_weight)
        self.hull_psi_weight = float(hull_psi_weight)
        self._donor_hull_psi_cache: np.ndarray | None = None
        self.donor_level = str(donor_level)
        if self.donor_level not in ("cell", "source", "crushed", "all"):
            raise ValueError(
                f"donor_level must be 'cell', 'source', 'crushed' or 'all', got {donor_level!r}"
            )
        self._donor_cell = self.cell
        if self.donor_level != "cell":
            key = {
                "source": self.cell.source,
                "crushed": "__crushed__",
                "all": "__all__",
            }[self.donor_level]
            probe = size_bin if self.donor_level == "crushed" else None
            try:
                self._donor_cell = registry.resolve(key, probe, min_proto=1)
            except KeyError:
                self._donor_cell = self.cell
        self._rng = np.random.default_rng(int(seed))
        self._used = np.zeros(self._donor_cell.n_proto, dtype=np.int64)
        self._proto_radial: dict[int, np.ndarray] = {}
        self._tex = spectrum_texture(self.subdiv, registry.l_max)
        asked = int(l_max if l_max is not None else registry.l_max)
        self.l_max = min(asked, max_l_for_dirs(len(self._tex.dirs)))
        self._basis, self._ls = real_sh_basis(self._tex.dirs, self.l_max)
        self._basis_smooth = self._basis[:, self._ls <= 2]
        self._pinv_smooth = np.linalg.pinv(self._basis_smooth)
        self._pinv_full: np.ndarray | None = None

    @property
    def n_coef(self) -> int:
        return int(self._basis.shape[1])

    def envelope(self) -> dict[str, tuple[float, float]]:
        return dict(self.cell.envelope)

    def feasible(
        self, sphericity: float, elongation: float, flatness: float, *, tol: float = 0.0
    ) -> bool:
        env = self.cell.envelope
        if not env:
            return True
        values = {
            "sphericity": float(sphericity),
            "elongation": float(elongation),
            "flatness": float(flatness),
        }
        return all(
            (
                lo - tol <= value <= hi + tol
                for key, value in values.items()
                for lo, hi in [env.get(key, (-np.inf, np.inf))]
            )
        )

    def reachable(
        self, volume: float, elongation: float, flatness: float, sphericity: float
    ) -> dict:
        pick = self._pick(elongation, flatness, None, sphericity=sphericity)
        verts, faces = self._prototype_surface(pick)
        mapped, faces = map_surface_to_morphology(
            verts, faces, float(volume), elongation, flatness
        )
        base = radial_from_mesh(self._tex.dirs, mapped, faces, mapped.mean(axis=0))
        vol, _ = self._tex.vol_area(base[:, None])
        base = base * (float(volume) / float(vol[0])) ** (1.0 / 3.0)
        smooth = self._smooth_part(base)
        hi_cap = self._max_mult(base, smooth)

        def psi_at(mult: float) -> float:
            radii = np.maximum(smooth + float(mult) * (base - smooth), 0.0001)
            v, a = self._tex.vol_area(radii[:, None])
            return float((36 * np.pi * float(v[0]) ** 2) ** (1 / 3) / float(a[0]))

        psi_max, psi_min = (psi_at(0.0), psi_at(hi_cap))
        return {
            "prototype": self._donor_cell.names[pick],
            "psi_max": psi_max,
            "psi_min": psi_min,
            "mult_max": float(hi_cap),
            "target": float(sphericity),
            "reachable": bool(psi_min - 1e-09 <= float(sphericity) <= psi_max + 1e-09),
            "side": "above"
            if float(sphericity) > psi_max
            else "below"
            if float(sphericity) < psi_min
            else "in",
        }

    def generate(
        self,
        volume: float,
        elongation: float,
        flatness: float,
        sphericity: float,
        *,
        prototype: str | None = None,
        hull_sphericity: float | None = None,
    ) -> SpectrumParticle:
        if self.mode == "prototype":
            return self._generate_prototype(
                volume,
                elongation,
                flatness,
                sphericity,
                prototype=prototype,
                hull_sphericity=hull_sphericity,
            )
        if self.mode == "facet":
            return self._generate_facet(volume, elongation, flatness, sphericity)
        if self.mode == "texture":
            return self._generate_texture(volume, elongation, flatness, sphericity)

    def generate_many(
        self, targets, *, columns: dict[str, str] | None = None
    ) -> list[SpectrumParticle]:
        cols = {
            "volume": "target_volume",
            "elongation": "Geometry_Elongation",
            "flatness": "Geometry_Flatness",
            "sphericity": "Geometry_Sphericity",
        }
        cols.update(columns or {})
        hull_col = cols.get("hull_sphericity")
        out: list[SpectrumParticle] = []
        for _, row in targets.iterrows():
            hull_psi = (
                float(row[hull_col])
                if hull_col
                and hull_col in targets.columns
                and np.isfinite(float(row[hull_col]))
                else None
            )
            out.append(
                self.generate(
                    float(row[cols["volume"]]),
                    float(row[cols["elongation"]]),
                    float(row[cols["flatness"]]),
                    float(row[cols["sphericity"]]),
                    hull_sphericity=hull_psi,
                )
            )
        return out

    def _raw_surface(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        cell = self._donor_cell
        key = (cell.source_of(index), cell.names[index])
        if key not in _SURFACE_CACHE:
            _SURFACE_CACHE[key] = _read_surface(*key)
        return _SURFACE_CACHE[key]

    def _donor_hull_psi(self) -> np.ndarray:
        if self._donor_hull_psi_cache is not None:
            return self._donor_hull_psi_cache
        cell = self._donor_cell
        cached = np.asarray(getattr(cell, "proto_hull_psi", np.zeros(0)), dtype=float)
        if cached.size == cell.n_proto and np.isfinite(cached).all():
            self._donor_hull_psi_cache = cached
            return cached
        out = np.full(int(cell.n_proto), np.nan)
        for i in range(int(cell.n_proto)):
            if cached.size == cell.n_proto and np.isfinite(cached[i]):
                out[i] = float(cached[i])
                continue
            try:
                verts, _faces = self._raw_surface(i)
                hull = ConvexHull(np.asarray(verts, dtype=float))
                out[i] = float(
                    (36.0 * np.pi * hull.volume**2) ** (1.0 / 3.0) / hull.area
                )
            except Exception:
                continue
        self._donor_hull_psi_cache = out
        return out

    def _pick(
        self,
        elongation: float,
        flatness: float,
        prototype: str | None,
        sphericity: float | None = None,
        hull_sphericity: float | None = None,
    ) -> int:
        cell = self._donor_cell
        if prototype is not None:
            hits = [j for j, name in enumerate(cell.names) if name == prototype]
            if not hits:
                raise KeyError(f"prototype {prototype!r} not in donor pool {cell.key}")
            self._used[hits[0]] += 1
            return hits[0]
        tgt = np.log([max(float(elongation), 1.0), max(float(flatness), 1.0)])
        ext = np.log(
            np.maximum(np.column_stack([cell.elongation, cell.flatness]), 1e-09)
        )
        cost = np.abs(ext - tgt[None, :]).sum(axis=1) + self.diversity * self._used
        if sphericity is not None and self.psi_weight > 0.0:
            cost = cost + self.psi_weight * (np.abs(cell.psi - float(sphericity)) / 0.1)
        if hull_sphericity is not None and self.hull_psi_weight > 0.0:
            hull_psi = self._donor_hull_psi()
            cost = cost + self.hull_psi_weight * (
                np.abs(hull_psi - float(hull_sphericity)) / 0.1
            )
        cand = np.argsort(cost, kind="stable")[: max(1, self.n_candidates)]
        pick = int(cand[int(self._rng.integers(len(cand)))])
        self._used[pick] += 1
        return pick

    def warm_donor_cache(self, picks) -> int:
        if self.donor_rotation_deg > 0.0:
            return 0
        _names = self._donor_cell.names
        _index = {nm: i for i, nm in enumerate(_names)}
        n = 0
        for nm in dict.fromkeys((str(x) for x in picks)):
            pk = _index.get(nm)
            if pk is None:
                continue
            if pk in self._proto_radial:
                continue
            verts, faces = self._prototype_surface(pk)
            self._proto_radial[pk] = radial_from_mesh(
                self._tex.dirs, verts, faces, verts.mean(axis=0)
            )
            n += 1
        return n

    def _generate_prototype(
        self,
        volume: float,
        elongation: float,
        flatness: float,
        sphericity: float,
        *,
        prototype: str | None,
        hull_sphericity: float | None = None,
    ) -> SpectrumParticle:
        pick = self._pick(
            elongation,
            flatness,
            prototype,
            sphericity=sphericity,
            hull_sphericity=hull_sphericity,
        )
        name = self._donor_cell.names[pick]
        base = None
        if self.donor_rotation_deg <= 0.0:
            base = self._proto_radial.get(pick)
        if base is None:
            verts, faces = self._prototype_surface(pick)
            base = radial_from_mesh(self._tex.dirs, verts, faces, verts.mean(axis=0))
            if self.donor_rotation_deg <= 0.0:
                self._proto_radial[pick] = base
        vol, _ = self._tex.vol_area(base[:, None])
        base = base * (float(volume) / float(vol[0])) ** (1.0 / 3.0)
        radii, mult, psi, reached = self._alternate(
            base, float(volume), elongation, flatness, float(sphericity)
        )
        extra = {}
        if hull_sphericity is not None and self.hull_psi_weight > 0.0:
            extra = {
                "hull_psi_donor": float(self._donor_hull_psi()[pick]),
                "target_hull_psi": float(hull_sphericity),
            }
        return self._pack(
            radii,
            psi,
            float(volume),
            elongation,
            flatness,
            mult,
            mode="prototype",
            prototype=name,
            reached=reached,
            extra=extra,
        )

    def _prototype_surface(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        verts, faces = self._raw_surface(index)
        if self.donor_rotation_deg <= 0.0 or self.mode != "prototype":
            return (verts, faces)
        q = _random_rotation(self._rng, max_deg=self.donor_rotation_deg)
        c = verts.mean(axis=0)
        return ((verts - c) @ q.T + c, faces)

    def _alternate(
        self,
        base: np.ndarray,
        volume: float,
        elongation: float,
        flatness: float,
        sphericity: float,
        *,
        rounds: int = 3,
    ) -> tuple[np.ndarray, float, float, bool]:
        radii, mult, reached = (None, 0.0, True)
        if self.legacy_sh_lever:
            for _ in range(max(int(rounds), 1)):
                radii, mult, reached = self._legacy_step(base, volume, sphericity)
                mapped, faces = map_surface_to_morphology(
                    radii[:, None] * self._tex.dirs,
                    self._tex.faces,
                    volume,
                    elongation,
                    flatness,
                )
                base = radial_from_mesh(
                    self._tex.dirs, mapped, faces, mapped.mean(axis=0)
                )
                vol, _area = self._tex.vol_area(base[:, None])
                base = base * (volume / float(vol[0])) ** (1.0 / 3.0)
            radii, mult, reached = self._legacy_step(base, volume, sphericity)
            return (radii, mult, self._psi_of(radii), reached)
        for _ in range(max(int(rounds), 1)):
            mult, _psi, reached = self._match_psi(base, sphericity)
            radii, _psi, _vol = self._finalise(base, mult, volume)
            mapped, faces = map_surface_to_morphology(
                radii[:, None] * self._tex.dirs,
                self._tex.faces,
                volume,
                elongation,
                flatness,
            )
            base = radial_from_mesh(self._tex.dirs, mapped, faces, mapped.mean(axis=0))
            vol, _area = self._tex.vol_area(base[:, None])
            base = base * (volume / float(vol[0])) ** (1.0 / 3.0)
        mult, _psi, reached = self._match_psi(base, sphericity)
        radii, psi, _vol = self._finalise(base, mult, volume)
        return (radii, mult, psi, reached)

    def _rotated_texture(
        self, delta: np.ndarray, rng: np.random.Generator, max_deg: float = 180.0
    ) -> np.ndarray:
        q = _random_rotation(rng, max_deg=float(max_deg))
        if self._pinv_full is None:
            self._pinv_full = np.linalg.pinv(self._basis)
        c = self._pinv_full @ delta
        basis_r, _ = real_sh_basis(self._tex.dirs @ q.T, self.l_max)
        return basis_r @ c

    def _generate_texture(
        self,
        volume: float,
        elongation: float,
        flatness: float,
        sphericity: float,
        *,
        form_donor: str | None = None,
        texture_donor: str | None = None,
    ) -> SpectrumParticle:
        ia = self._pick(elongation, flatness, form_donor, sphericity=sphericity)
        sig_t = self.cell.sigma_for_psi(float(sphericity))
        if texture_donor is not None:
            ib = self._pick(elongation, flatness, texture_donor, sphericity=sphericity)
        elif self.texture_same_donor:
            ib = ia
        elif np.isfinite(sig_t) and len(self._donor_cell.proto_texture_sigma):
            dev = np.abs(
                np.asarray(self._donor_cell.proto_texture_sigma, float) - sig_t
            )
            dev = np.where(np.isfinite(dev), dev, np.inf) + self.diversity * self._used
            cand = np.argsort(dev, kind="stable")[: max(1, self.n_candidates)]
            ib = int(cand[int(self._rng.integers(len(cand)))])
            self._used[ib] += 1
        else:
            ib = ia
        va, fa = self._prototype_surface(ia)
        vb, fb = self._prototype_surface(ib)
        base_a = radial_from_mesh(self._tex.dirs, va, fa, va.mean(axis=0))
        base_b = radial_from_mesh(self._tex.dirs, vb, fb, vb.mean(axis=0))
        smooth_a = self._smooth_part(base_a)
        delta_b = (base_b - self._smooth_part(base_b)) / float(base_b.mean())
        delta_r = self._rotated_texture(
            delta_b, self._rng, max_deg=float(self.texture_rotation_deg)
        )
        sig = float(sig_t) if np.isfinite(sig_t) and sig_t > 0 else 0.15
        cur = float(delta_r.std()) or 1e-12
        base = smooth_a * (1.0 + delta_r * (sig / cur))
        vol, _area = self._tex.vol_area(base[:, None])
        base = base * (float(volume) / float(vol[0])) ** (1.0 / 3.0)
        radii, mult, psi, reached = self._alternate(
            base, float(volume), elongation, flatness, float(sphericity)
        )
        return self._pack(
            radii,
            psi,
            float(volume),
            elongation,
            flatness,
            mult,
            mode="texture",
            prototype=self._donor_cell.names[ia],
            reached=reached,
            extra={
                "texture_donor": self._donor_cell.names[ib],
                "texture_sigma_target": float(sig),
            },
        )

    def _facet_core(
        self, n_vertex: int, rng: np.random.Generator, jitter: float = 0.25
    ) -> np.ndarray:
        i = np.arange(int(n_vertex)) + 0.5
        phi = np.arccos(1.0 - 2.0 * i / int(n_vertex))
        theta = np.pi * (1.0 + 5.0**0.5) * i
        base = np.column_stack(
            [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
        )
        r = np.maximum(1.0 + float(jitter) * rng.standard_normal(int(n_vertex)), 0.35)
        hv, hf = hull_of(base * r[:, None])
        return radial_from_mesh(self._tex.dirs, hv, hf, np.zeros(3))

    def _radial_stats(self, radii: np.ndarray, volume: float) -> dict:
        vol, area = self._tex.vol_area(radii[:, None])
        radii = radii * (float(volume) / float(vol[0])) ** (1.0 / 3.0)
        vol, area = self._tex.vol_area(radii[:, None])
        verts = radii[:, None] * self._tex.dirs
        hv, hf = hull_of(verts)
        return {
            "radii": radii,
            "psi": float((36 * np.pi * float(vol[0]) ** 2) ** (1 / 3) / float(area[0])),
            "facet": float(facet_share(hv, hf)),
            "v_hull_ratio": float(mesh_volume(hv, hf) / float(volume)),
        }

    def _match_depth(
        self,
        radii: np.ndarray,
        volume: float,
        target: float,
        *,
        fields: list[np.ndarray],
    ) -> tuple[float, np.ndarray, float]:
        pits = list(fields)

        def psi_at(depth: float) -> float:
            carried = radii
            for g in pits:
                carried = carried * (1.0 - float(depth) * g)
            return float(self._radial_stats(carried, volume)["psi"])

        hi_psi = psi_at(0.0)
        if target >= hi_psi:
            return (0.0, self._radial_stats(radii, volume)["radii"], hi_psi)
        lo, hi = (0.0, 0.95)
        if psi_at(hi) > target:
            lo = hi
        else:
            for _ in range(26):
                mid = 0.5 * (lo + hi)
                if psi_at(mid) > target:
                    lo = mid
                else:
                    hi = mid
        depth = 0.5 * (lo + hi)
        carried = radii
        for g in pits:
            carried = carried * (1.0 - depth * g)
        stats = self._radial_stats(carried, volume)
        return (depth, stats["radii"], float(stats["psi"]))

    def _pit_field(self, width: float, rng: np.random.Generator) -> np.ndarray:
        a = rng.standard_normal(3)
        a /= max(float(np.linalg.norm(a)), 1e-12)
        return np.exp(-(((1.0 - self._tex.dirs @ a) / max(float(width), 1e-06)) ** 2))

    def _generate_facet(
        self,
        volume: float,
        elongation: float,
        flatness: float,
        sphericity: float,
        *,
        rounds: int = 4,
    ) -> SpectrumParticle:
        rng = self._rng
        f_t = self.cell.facet_share_median
        f_t = float(f_t) if np.isfinite(f_t) else 0.04
        n_vertex = (
            self.facet_n_vertex
            if self.facet_n_vertex is not None
            else int(np.clip(round(0.55 / max(f_t, 0.001)), 6, 60))
        )
        widths = (0.3, 0.2, 0.14, 0.1, 0.07, 0.05)
        n_pits = 6
        pits = {w: [self._pit_field(w, rng) for _ in range(n_pits)] for w in widths}
        base = self._radial_stats(self._facet_core(n_vertex, rng), volume)["radii"]
        e_map, f_map = (float(elongation), float(flatness))
        depth, width, psi, carved = (0.0, widths[0], float("nan"), base)
        for _ in range(max(int(rounds), 1)):
            mapped, faces = map_surface_to_morphology(
                base[:, None] * self._tex.dirs, self._tex.faces, volume, e_map, f_map
            )
            base = self._radial_stats(
                radial_from_mesh(self._tex.dirs, mapped, faces, mapped.mean(axis=0)),
                volume,
            )["radii"]
            axes = np.linalg.eigh(
                compute_surface_covariance(
                    base[:, None] * self._tex.dirs, self._tex.faces
                )
            )[1][:, ::-1]
            best = None
            for w in widths:
                field = [g * self._axis_mask(axes) for g in pits[w]]
                depth_k, carved_k, psi_k = self._match_depth(
                    base, volume, float(sphericity), fields=field
                )
                err = abs(psi_k - float(sphericity))
                if best is None or err < best[3]:
                    best = (depth_k, carved_k, psi_k, err, w)
                if err <= 0.0002:
                    break
            depth, carved, psi, _err, width = best
            e_c, f_c = compute_target_form_ratios(
                carved[:, None] * self._tex.dirs, self._tex.faces
            )
            e_map *= (float(elongation) / max(float(e_c), 1e-09)) ** 0.8
            f_map *= (float(flatness) / max(float(f_c), 1e-09)) ** 0.8
        stats = self._radial_stats(carved, volume)
        return self._pack(
            carved,
            float(psi),
            float(volume),
            elongation,
            flatness,
            depth,
            mode="facet",
            prototype=None,
            reached=bool(abs(psi - float(sphericity)) <= 0.02),
            extra={
                "facet_share": float(stats["facet"]),
                "v_hull_ratio": float(stats["v_hull_ratio"]),
                "n_vertex": int(n_vertex),
                "n_pits": int(n_pits),
                "pit_width": float(width),
                "pit_depth": float(depth),
                "facet_share_real": float(f_t),
            },
        )

    def _axis_mask(self, axes: np.ndarray, mask: float = 0.22) -> np.ndarray:
        out = np.ones(len(self._tex.dirs))
        for ax in np.asarray(axes, float).T:
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            align = np.abs(self._tex.dirs @ ax)
            out *= 1.0 - np.exp(-(((1.0 - align) / float(mask)) ** 2))
        return out

    def _psi_of(self, radii: np.ndarray) -> float:
        vol, area = self._tex.vol_area(radii[:, None])
        return float((36 * np.pi * float(vol[0]) ** 2) ** (1 / 3) / float(area[0]))

    def _legacy_step(
        self, base: np.ndarray, volume: float, sphericity: float
    ) -> tuple[np.ndarray, float, bool]:
        r_eq = float(base.mean())
        c = self._basis.T @ (base / r_eq) / len(base)
        hi_l = self._ls >= 3

        def psi_at(mult: float) -> float:
            c2 = c.copy()
            c2[hi_l] = c[hi_l] * mult
            return self._psi_of(r_eq * (self._basis @ c2))

        if sphericity >= psi_at(0.0):
            mult, reached = (0.0, bool(sphericity <= psi_at(0.0) + 1e-09))
        elif sphericity <= psi_at(80.0):
            mult, reached = (80.0, False)
        else:
            lo, hi = (0.0, 80.0)
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if psi_at(mid) > sphericity:
                    lo = mid
                else:
                    hi = mid
            mult, reached = (0.5 * (lo + hi), True)
        c2 = c.copy()
        c2[hi_l] = c[hi_l] * mult
        radii = np.maximum(r_eq * (self._basis @ c2), 0.0001)
        vol, _area = self._tex.vol_area(radii[:, None])
        return (radii * (volume / float(vol[0])) ** (1.0 / 3.0), mult, reached)

    @staticmethod
    def _max_mult(base: np.ndarray, smooth: np.ndarray, margin: float = 0.98) -> float:
        d = np.asarray(base, float) - np.asarray(smooth, float)
        neg = d < -1e-12
        if not np.any(neg):
            return 80.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.asarray(smooth, float)[neg] / -d[neg]
        ratio = ratio[np.isfinite(ratio)]
        if ratio.size == 0:
            return 80.0
        return float(np.clip(float(np.min(ratio)) * float(margin), 0.0, 80.0))

    def _smooth_part(self, radii: np.ndarray) -> np.ndarray:
        return self._basis_smooth @ (self._pinv_smooth @ radii)

    def _match_psi(self, base: np.ndarray, target: float) -> tuple[float, float, bool]:
        smooth = self._smooth_part(base)
        hi_cap = self._max_mult(base, smooth)

        def psi_at(mult: float) -> float:
            radii = np.maximum(smooth + float(mult) * (base - smooth), 0.0001)
            vol, area = self._tex.vol_area(radii[:, None])
            return float((36 * np.pi * float(vol[0]) ** 2) ** (1 / 3) / float(area[0]))

        hi_psi, lo_psi = (psi_at(0.0), psi_at(hi_cap))
        if target >= hi_psi:
            return (0.0, hi_psi, bool(target <= hi_psi + 1e-09))
        if target <= lo_psi:
            return (hi_cap, lo_psi, False)
        lo, hi = (0.0, hi_cap)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if psi_at(mid) > target:
                lo = mid
            else:
                hi = mid
        mult = 0.5 * (lo + hi)
        return (mult, psi_at(mult), True)

    def _finalise(
        self, base: np.ndarray, mult: float, volume: float
    ) -> tuple[np.ndarray, float, float]:
        smooth = self._smooth_part(base)
        radii = np.maximum(smooth + float(mult) * (base - smooth), 0.0001)
        vol, _area = self._tex.vol_area(radii[:, None])
        radii = radii * (float(volume) / float(vol[0])) ** (1.0 / 3.0)
        vol, area = self._tex.vol_area(radii[:, None])
        psi = float((36 * np.pi * float(vol[0]) ** 2) ** (1 / 3) / float(area[0]))
        return (radii, psi, float(vol[0]))

    def _pack(
        self,
        radii: np.ndarray,
        psi: float,
        target_volume: float,
        elongation: float,
        flatness: float,
        mult: float,
        *,
        mode: str,
        prototype: str | None,
        reached: bool,
        extra: dict | None = None,
    ) -> SpectrumParticle:
        verts = radii[:, None] * self._tex.dirs
        hull = ConvexHull(verts)
        offset = verts[hull.vertices].mean(axis=0)
        verts_c = verts - offset
        hv, hf = hull_of(verts_c)
        hull_vol = float(mesh_volume(hv, hf))
        e_c, f_c = compute_target_form_ratios(verts, self._tex.faces)
        return SpectrumParticle(
            cell_key=self.cell.key,
            rung=self.cell.rung,
            mode=mode,
            prototype=prototype,
            subdiv=self.subdiv,
            dirs=self._tex.dirs,
            faces=self._tex.faces,
            radii=radii,
            volume=float(mesh_volume(verts, self._tex.faces)),
            area=float(mesh_area(verts, self._tex.faces)),
            psi=float(psi),
            elongation=float(e_c),
            flatness=float(f_c),
            amp_mult=float(mult),
            hull_vertices=hv,
            hull_faces=hf,
            hull_volume_ratio=float(hull_vol / max(float(target_volume), 1e-30)),
            surface_offset=-offset,
            report={
                "facet_share": float(facet_share(hv, hf)),
                "reached": bool(reached),
                "l_max": int(self.l_max),
                "n_coef": int(self.n_coef),
                "n_faces": int(len(self._tex.faces)),
                "surface_offset": [float(x) for x in -offset],
                "target_volume": float(target_volume),
                "target_elongation": float(elongation),
                "target_flatness": float(flatness),
                **(extra or {}),
            },
        )


_SURFACE_CACHE: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
_SURFACE_ROOT = PACKAGE_ROOT / "data" / "Reconstructed" / "SH_Reconstruct_25"


def _read_surface(source: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    from laguerre_core.free_domain._shape_library import surface_source_root

    path = surface_source_root(str(source)) / f"{name}.obj"
    if not path.exists():
        raise FileNotFoundError(f"prototype surface {path} is missing")
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open() as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    v = np.asarray(verts, float)
    return (v - v.mean(axis=0), np.asarray(faces, np.int64))


def build_measured_radii(
    volumes,
    elongations,
    flatnesses,
    sphericities,
    sources,
    *,
    dirs,
    subdiv: int = 3,
    seed: int = 2026,
    donor_level: str = "source",
    registry: SurfaceSpectrumRegistry | None = None,
    log=None,
    workers: int = 0,
) -> np.ndarray:
    import numpy as _np

    reg = SurfaceSpectrumRegistry.load() if registry is None else registry
    vol = _np.asarray(volumes, float)
    elo = _np.asarray(elongations, float)
    fla = _np.asarray(flatnesses, float)
    psi = _np.asarray(sphericities, float)
    srcs = list(sources)
    n = len(vol)
    m = len(_np.asarray(dirs))
    out = _np.zeros((n, m), _np.float32)

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)

    r_eq = (3.0 * vol / (4.0 * _np.pi)) ** (1.0 / 3.0)
    sbin_of = _np.where(
        r_eq >= 2.36, "2.36-4.75mm", _np.where(r_eq >= 1.18, "1.18-2.36mm", "0-1.18mm")
    )
    keys = sorted({(str(srcs[i]), str(sbin_of[i])) for i in range(n)})
    _log(
        f"measured base: {n} particles -> {len(keys)} (source, bin) routes, subdiv {subdiv}, donor level {donor_level}"
    )
    if int(workers) <= 0:
        workers = max(1, min(8, (os.cpu_count() or 2) - 1))
    workers = max(1, int(workers))
    ok = 0
    for src, sbin in keys:
        idx = _np.flatnonzero(
            [str(srcs[i]) == src and str(sbin_of[i]) == sbin for i in range(n)]
        )
        try:
            gen = SurfaceSpectrumGenerator(
                reg,
                source=src,
                size_bin=sbin,
                subdiv=int(subdiv),
                seed=int(seed),
                donor_level=str(donor_level),
            )
        except Exception as ex:
            _log(
                f"  ⚠ {src}|{sbin} generator unavailable ({type(ex).__name__}: {ex}); falling back to the room base for {len(idx)} particles"
            )
            continue
        pname = gen._donor_cell.names
        picks = [
            pname[
                gen._pick(float(elo[j]), float(fla[j]), None, sphericity=float(psi[j]))
            ]
            for j in idx
        ]
        if workers > 1 and len(idx) > 4 * workers:
            _warm = gen.warm_donor_cache(picks)
            _log(
                f"    prewarmed {_warm} donor radial fields (computed before fork => children inherit via CoW; otherwise every worker recomputes them)"
            )
            global _GEN_WORKER
            _GEN_WORKER = {
                "gen": gen,
                "vol": vol,
                "elo": elo,
                "fla": fla,
                "psi": psi,
                "idx": idx,
                "picks": picks,
                "m": m,
            }
            parts = [
                c.tolist() for c in _np.array_split(_np.arange(len(idx)), workers * 4)
            ]
            try:
                with mp.get_context("fork").Pool(workers) as pool:
                    res = pool.map(_gen_chunk, parts, chunksize=1)
            finally:
                _GEN_WORKER = None
            got = [t for chunk in res for t in chunk]
        else:
            got = _gen_range(
                list(range(len(idx))), gen, vol, elo, fla, psi, idx, picks, m
            )
        for j, r in got:
            out[j] = r.astype(_np.float32)
            ok += 1
        _log(
            f"  {src}|{sbin}: {len(idx)} particles (rung={gen.cell.rung}, {workers} workers)"
        )
    _log(f"measured base: generated {ok}/{n} (the rest fall back to the room base)")
    return out


_GEN_WORKER: dict | None = None


def _gen_range(ks, gen, vol, elo, fla, psi, idx, picks, m):
    out = []
    for t in ks:
        j = int(idx[t])
        try:
            part = gen.generate(
                float(vol[j]),
                float(elo[j]),
                float(fla[j]),
                float(psi[j]),
                prototype=str(picks[t]),
            )
            r = np.asarray(part.radii, float)
            if r.shape[0] == m and np.all(np.isfinite(r)) and (float(r.min()) > 0.0):
                out.append((j, r))
        except Exception:
            pass
    return out


def _gen_chunk(ks):
    w = _GEN_WORKER
    assert w is not None
    return _gen_range(
        ks,
        w["gen"],
        w["vol"],
        w["elo"],
        w["fla"],
        w["psi"],
        w["idx"],
        w["picks"],
        w["m"],
    )


def build_spectrum_hulls(
    volumes,
    elongations,
    flatnesses,
    sphericities=None,
    *,
    sphericities_hull=None,
    source: str = "LS-coarse",
    size_bin: str | None = None,
    subdiv: int = 3,
    mode: str = "prototype",
    seed: int = 0,
    n_candidates: int = 6,
    registry: SurfaceSpectrumRegistry | None = None,
    envelope_ratio: float = 1.45,
    keep_surface: bool = True,
    donor_level: str = "cell",
    donor_rotation_deg: float = 0.0,
    psi_weight: float = 0.0,
    hull_psi_weight: float = 0.0,
) -> list[MorphologyHull]:
    from laguerre_core.surface_texture._body_envelope import body_semi_axes

    reg = registry if registry is not None else SurfaceSpectrumRegistry.load()
    gen = SurfaceSpectrumGenerator(
        reg,
        source=source,
        size_bin=size_bin,
        subdiv=subdiv,
        mode=mode,
        seed=seed,
        n_candidates=n_candidates,
        donor_level=donor_level,
        donor_rotation_deg=float(donor_rotation_deg),
        psi_weight=float(psi_weight),
        hull_psi_weight=float(hull_psi_weight),
    )
    vols = [float(x) for x in volumes]
    elos = [float(x) for x in elongations]
    flas = [float(x) for x in flatnesses]
    if not len(vols) == len(elos) == len(flas):
        raise ValueError(
            f"lengths of volumes/elongations/flatnesses differ: {len(vols)}/{len(elos)}/{len(flas)}"
        )
    psi_req = (
        [float("nan")] * len(vols)
        if sphericities is None
        else [float(x) for x in sphericities]
    )
    if len(psi_req) != len(vols):
        raise ValueError(f"sphericities length {len(psi_req)} != {len(vols)}")
    psi_hull_req = (
        [float("nan")] * len(vols)
        if sphericities_hull is None
        else [float(x) for x in sphericities_hull]
    )
    if len(psi_hull_req) != len(vols):
        raise ValueError(f"sphericities_hull length {len(psi_hull_req)} != {len(vols)}")
    hulls: list[MorphologyHull] = []
    for k, (v_target, e, f) in enumerate(zip(vols, elos, flas, strict=True)):
        psi_t = psi_req[k]
        if not np.isfinite(psi_t):
            psi_t = float(np.median(gen.cell.psi))
        hull_t = psi_hull_req[k]
        part = gen.generate(
            float(v_target),
            float(e),
            float(f),
            float(psi_t),
            hull_sphericity=None if not np.isfinite(hull_t) else float(hull_t),
        )
        hv, hf = part.hull()
        hull_vol = float(mesh_volume(hv, hf))
        hull_area = float(mesh_area(hv, hf))
        hull_psi = float((36.0 * np.pi * hull_vol**2) ** (1.0 / 3.0) / hull_area)
        semi = body_semi_axes(hull_vol, float(e), float(f))
        ratio = float(np.max(np.linalg.norm(hv / semi[None, :], axis=1)))
        target = {
            "volume": float(v_target),
            "elongation": float(e),
            "flatness": float(f),
            "source": f"spectrum:{source}",
            "spectrum_cell": part.cell_key,
            "spectrum_rung": part.rung,
            "spectrum_mode": part.mode,
            "spectrum_prototype": part.prototype,
            "spectrum_amp_mult": float(part.amp_mult),
            "spectrum_facet_share": float(part.report.get("facet_share", np.nan)),
            "spectrum_hull_ratio": float(part.hull_volume_ratio),
            "spectrum_psi": float(part.psi),
            "spectrum_hull_psi": hull_psi,
            "spectrum_subdiv": int(part.subdiv),
            "spectrum_donor_level": str(donor_level),
            "spectrum_donor_rotation_deg": float(donor_rotation_deg),
            "spectrum_target_psi": float(psi_t),
            "spectrum_target_hull_psi": float("nan")
            if not np.isfinite(hull_t)
            else float(hull_t),
            "spectrum_donor_hull_psi": float(part.report.get("hull_psi_donor", np.nan)),
            "spectrum_psi_weight": float(psi_weight),
            "spectrum_hull_psi_weight": float(hull_psi_weight),
            "envelope_ratio": float(envelope_ratio),
        }
        if keep_surface:
            target["surface_radii"] = part.radii
            target["surface_dirs"] = part.dirs
            target["surface_faces"] = part.faces
            target["surface_offset"] = part.surface_offset
        reached = bool(part.report.get("reached", True))
        hulls.append(
            MorphologyHull(
                vertices=hv,
                faces=np.asarray(hf, np.int64),
                volume=hull_vol,
                area=hull_area,
                sphericity=hull_psi,
                elongation=float(part.elongation),
                flatness=float(part.flatness),
                envelope_ratio_required=ratio,
                reached=reached,
                feasible=bool(ratio <= float(envelope_ratio) + 1e-09 and reached),
                n_vertices=int(len(hv)),
                amplitude=float(part.amp_mult),
                target=target,
            )
        )
    return hulls
