from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

FINE_NPZ_NAMES = ("fine_bodies.npz", "fine_carved.npz")
_DELIVERY_REQUIRED = (
    "particle_ids",
    "refused",
    "radii",
    "centroids",
    "icosphere_vertices",
    "icosphere_faces",
)
FINE_BINS = (0.15, 0.3, 0.6, 1.18, 2.36, 4.75)


@dataclass
class FineArtifact:
    path: Path
    kind: str
    basis: str
    n: int
    particle_ids: np.ndarray
    centroids: np.ndarray
    radii: np.ndarray
    dirs: np.ndarray
    faces: np.ndarray
    target_volume: np.ndarray
    volume: np.ndarray
    volume_error: np.ndarray
    refused: np.ndarray
    refuse_reason: np.ndarray
    fit: np.ndarray
    raw_volume: np.ndarray
    fit_attempt: np.ndarray
    form_err: np.ndarray
    base_err: np.ndarray
    shrink_k: np.ndarray
    thin_ratio: np.ndarray
    residual: np.ndarray
    aspect: np.ndarray
    psi: np.ndarray
    elongation: np.ndarray
    flatness: np.ndarray
    target_psi: np.ndarray
    target_elongation: np.ndarray
    target_flatness: np.ndarray
    rotations: np.ndarray | None = None
    demoted_field: np.ndarray | None = None
    compensate_loss: np.ndarray | None = None
    schema_version: int = 0
    extra: dict | None = None
    native_meshes: dict | None = None
    native_allocations: dict | None = None

    @property
    def delivered(self) -> np.ndarray:
        return ~self.refused

    @property
    def demoted(self) -> np.ndarray:
        return self.refused & (self.refuse_reason == "demoted")


def _reason_of(raw) -> np.ndarray:
    from laguerre_core.free_domain._fine_delivery import REFUSE_REASON_ALIASES

    return np.asarray(
        [REFUSE_REASON_ALIASES.get(str(r), str(r)) for r in np.asarray(raw).tolist()],
        dtype="<U24",
    )


def aspect_from_radii(radii: np.ndarray) -> np.ndarray:
    r = np.asarray(radii, float)
    med = np.median(r, axis=1)
    return np.where(med > 0, r.max(axis=1) / np.maximum(med, 1e-300), 1.0)


def world_vertices(art: FineArtifact, sel: np.ndarray | None = None) -> np.ndarray:
    sel = np.arange(art.n) if sel is None else np.asarray(sel, np.int64)
    native = art.native_meshes or {}
    if any((int(i) in native for i in sel)):
        if len(sel) == 1:
            return np.asarray(native[int(sel[0])][0], float)[None, :, :]
        raise ValueError(
            "Native boundaries have variable topology; use mesh_at for each particle"
        )
    r = np.asarray(art.radii)[sel].astype(float, copy=False)
    c = np.asarray(art.centroids)[sel].astype(float, copy=False)
    local = r[:, :, None] * np.asarray(art.dirs, float)[None, :, :]
    if art.kind == "delivery" and art.rotations is not None:
        rot = np.asarray(art.rotations)[sel].astype(float, copy=False)
        return np.einsum("bij,bjk->bik", local, rot.transpose(0, 2, 1)) + c[:, None, :]
    return local + c[:, None, :]


def mesh_at(art: FineArtifact, row: int) -> tuple[np.ndarray, np.ndarray]:
    if int(row) in (art.native_meshes or {}):
        return art.native_meshes[int(row)]
    return (world_vertices(art, [int(row)])[0], np.asarray(art.faces, np.int64))


def form_ratios_from_mesh(
    art: FineArtifact, idx: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

    sel = np.flatnonzero(art.delivered if idx is None else np.asarray(idx, bool))
    elo = np.empty(len(sel))
    fla = np.empty(len(sel))
    for k in range(len(sel)):
        vertices, faces = mesh_at(art, int(sel[k]))
        elo[k], fla[k] = compute_target_form_ratios(vertices, faces)
    return (elo, fla)


def effective_form_ratios(art: FineArtifact) -> tuple[np.ndarray, np.ndarray, str]:
    elo = np.asarray(art.elongation, float)
    fla = np.asarray(art.flatness, float)
    ok = art.delivered
    if np.any(elo[ok]):
        return (elo, fla, "artifact")
    e_ok, f_ok = form_ratios_from_mesh(art)
    full_e = np.full(art.n, np.nan)
    full_f = np.full(art.n, np.nan)
    full_e[ok] = e_ok
    full_f[ok] = f_ok
    return (
        full_e,
        full_f,
        "recomputed from the delivered mesh — the artifact's elongation/flatness fields are unpopulated (all zero)",
    )


def locate(out_or_carve: Path) -> Path | None:
    d = Path(out_or_carve)
    carve = d if d.name == "carve" else d / "carve"
    for name in FINE_NPZ_NAMES:
        p = carve / name
        if p.exists():
            return p
    return None


def load(
    path: Path, *, fine_ids: np.ndarray | None = None, strict: bool = True
) -> FineArtifact:
    path = Path(path)
    z = np.load(path, allow_pickle=True)
    files = set(z.files)
    basis = str(z["fine_target"]) if "fine_target" in files else "unknown"
    if not set(_DELIVERY_REQUIRED) <= files:
        n = int(np.asarray(z["radii"]).shape[0])
        return FineArtifact(
            path=path,
            kind="textured_cell",
            basis=basis,
            n=n,
            particle_ids=np.asarray(z["particle_ids"], np.int64)
            if "particle_ids" in files
            else np.arange(n, dtype=np.int64),
            centroids=np.asarray(z["centroids"], float),
            radii=np.asarray(z["radii"], np.float32),
            dirs=np.asarray(z["icosphere_vertices"], float),
            faces=np.asarray(z["icosphere_faces"], np.int64),
            target_volume=np.asarray(z["targets"], float),
            volume=np.asarray(z["volume"], float)
            if "volume" in files
            else np.zeros(n, float),
            volume_error=np.asarray(z["volume_error"], float)
            if "volume_error" in files
            else np.zeros(n, float),
            refused=np.zeros(n, bool),
            refuse_reason=np.full(n, "", dtype="<U24"),
            raw_volume=np.full(n, np.nan),
            fit_attempt=np.full(n, np.nan),
            form_err=np.full(n, np.nan),
            base_err=np.full(n, np.nan),
            shrink_k=np.full(n, np.nan),
            fit=np.ones(n),
            thin_ratio=np.full(n, np.nan),
            residual=np.full(n, np.nan),
            aspect=aspect_from_radii(z["radii"]),
            psi=np.asarray(z["sphericity"], float)
            if "sphericity" in files
            else np.full(n, np.nan),
            elongation=np.asarray(z["elongation"], float)
            if "elongation" in files
            else np.full(n, np.nan),
            flatness=np.asarray(z["flatness"], float)
            if "flatness" in files
            else np.full(n, np.nan),
            target_psi=np.asarray(z["target_sphericity"], float)
            if "target_sphericity" in files
            else np.full(n, np.nan),
            target_elongation=np.asarray(z["target_elongation"], float)
            if "target_elongation" in files
            else np.full(n, np.nan),
            target_flatness=np.asarray(z["target_flatness"], float)
            if "target_flatness" in files
            else np.full(n, np.nan),
            rotations=np.asarray(z["rotations"], float)
            if "rotations" in files
            else None,
            extra={"schema": sorted(files)},
        )
    from laguerre_core.free_domain._native_fallback import unpack_meshes

    native = unpack_meshes(z)
    allocations = (
        {int(k): v for k, v in json.loads(str(z["native_allocations_json"])).items()}
        if "native_allocations_json" in z
        else {}
    )
    art = FineArtifact(
        path=path,
        native_meshes=native,
        native_allocations=allocations,
        kind="delivery",
        basis=basis,
        n=int(len(z["particle_ids"])),
        particle_ids=np.asarray(z["particle_ids"], np.int64),
        centroids=np.asarray(z["centroids"], float),
        radii=np.asarray(z["radii"], np.float32),
        dirs=np.asarray(z["icosphere_vertices"], float),
        faces=np.asarray(z["icosphere_faces"], np.int64),
        target_volume=np.asarray(z["targets"], float),
        volume=np.asarray(z["volume"], float),
        volume_error=np.asarray(z["volume_error"], float),
        refused=np.asarray(z["refused"], bool),
        refuse_reason=_reason_of(z["refuse_reason"])
        if "refuse_reason" in files
        else np.full(int(len(z["particle_ids"])), "", dtype="<U24"),
        fit=np.asarray(z["fit"], float)
        if "fit" in files
        else np.ones(int(len(z["particle_ids"]))),
        raw_volume=np.asarray(z["raw_volume"], float)
        if "raw_volume" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        fit_attempt=np.asarray(z["fit_attempt"], float)
        if "fit_attempt" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        form_err=np.asarray(z["form_err"], float)
        if "form_err" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        base_err=np.asarray(z["base_err"], float)
        if "base_err" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        shrink_k=np.asarray(z["shrink_k"], float)
        if "shrink_k" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        thin_ratio=np.asarray(z["thin_ratio"], float)
        if "thin_ratio" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        residual=np.asarray(z["residual"], float)
        if "residual" in files
        else np.full(int(len(z["particle_ids"])), np.nan),
        aspect=aspect_from_radii(z["radii"]),
        psi=np.asarray(z["sphericity"], float),
        elongation=np.asarray(z["elongation"], float),
        flatness=np.asarray(z["flatness"], float),
        target_psi=np.asarray(z["target_sphericity"], float),
        target_elongation=np.asarray(z["target_elongation"], float),
        target_flatness=np.asarray(z["target_flatness"], float),
        rotations=np.asarray(z["rotations"], float) if "rotations" in files else None,
        demoted_field=np.asarray(z["demoted"], bool) if "demoted" in files else None,
        compensate_loss=np.asarray(z["compensate_loss"], float)
        if "compensate_loss" in files
        else None,
        schema_version=int(np.asarray(z["schema_version"]).ravel()[0])
        if "schema_version" in files
        else 0,
        extra={
            k: float(z[k])
            if np.issubdtype(np.asarray(z[k]).dtype, np.number)
            else str(np.asarray(z[k]).ravel()[0])
            for k in ("volume_tol", "fine_target", "tau", "aspect_max")
            if k in files
        },
    )
    for i in native:
        art.aspect[i] = np.nan
    if strict:
        _guard(art, fine_ids=fine_ids)
    return art


def _guard(art: FineArtifact, *, fine_ids: np.ndarray | None) -> None:
    r = np.asarray(art.radii, float)
    if not np.isfinite(r).all():
        raise SystemExit(
            f"{art.path}: radii contain non-finite values - the delivered surface is not closed; refusing it as acceptance input"
        )
    zero = r.max(axis=1) <= 0.0
    for i, (vertices, faces) in (art.native_meshes or {}).items():
        from laguerre_core.free_domain._native_fallback import _manifold, mesh_measure

        if not 0 <= i < art.n or art.refused[i]:
            raise SystemExit(f"{art.path}: invalid native particle index {i}")
        if not np.isfinite(vertices).all():
            raise SystemExit(f"{art.path}: nonfinite native boundary")
        try:
            solid = _manifold(vertices - vertices.mean(axis=0), faces)
        except RuntimeError as exc:
            raise SystemExit(
                f"{art.path}: native particle {i} is not manifold ({exc})"
            ) from exc
        if len(solid.decompose()) != 1:
            raise SystemExit(f"{art.path}: native particle {i} is disconnected")
        volume = mesh_measure(vertices, faces)[0]
        if abs(volume / art.target_volume[i] - 1) > 1e-09:
            raise SystemExit(
                f"{art.path}: native particle {i} volume differs from its material target"
            )
        if not np.isfinite(art.volume[i]) or abs(volume / art.volume[i] - 1) > 1e-09:
            raise SystemExit(
                f"{art.path}: native particle {i} volume differs from its recorded volume"
            )
        zero[i] = False
    for i, allocation in (art.native_allocations or {}).items():
        if i not in (art.native_meshes or {}) or int(allocation["particle_id"]) != int(
            art.particle_ids[i]
        ):
            raise SystemExit(
                f"{art.path}: native allocation does not match its particle mesh"
            )
        donor = int(allocation["donor_cell"])
        if fine_ids is not None and (
            donor < 0 or donor >= len(fine_ids) or fine_ids[donor] >= 0
        ):
            raise SystemExit(
                f"{art.path}: native allocation donor is not a virtual-paste cell"
            )
    if art.schema_version >= 2 and art.refused.any():
        raise SystemExit(f"{art.path}: prescribed aggregate population incomplete")
    if not np.array_equal(zero, art.refused):
        raise SystemExit(
            f"{art.path}: `refused` disagrees with `radii == 0` ({int(zero.sum())} vs {int(art.refused.sum())}) - downstream would mistake flakes/empty bodies"
        )
    if art.demoted_field is not None and (
        not np.array_equal(art.demoted_field, art.demoted)
    ):
        raise SystemExit(
            f"{art.path}: stored `demoted` field disagrees with `refused & refuse_reason=='demoted'` ({int(art.demoted_field.sum())} vs {int(art.demoted.sum())}) - demotion ledger and geometry come from different sources"
        )
    if art.demoted.any():
        t = np.asarray(art.target_volume, float)
        if np.any(t[art.demoted] > 0.0):
            raise SystemExit(
                f"{art.path}: {int((t[art.demoted] > 0).sum())} demoted particles have target volume > 0 - demotion must zero the target (otherwise the material ledger counts it as aggregate)"
            )
    if art.compensate_loss is not None and len(art.compensate_loss) != art.n:
        raise SystemExit(
            f"{art.path}: compensate_loss length {len(art.compensate_loss)} != n {art.n}"
        )
    if fine_ids is not None:
        real = np.asarray(fine_ids, np.int64)
        real = np.sort(real[real >= 0])
        ids = np.sort(art.particle_ids)
        if len(ids) and (not np.isin(ids, real).all()):
            bad = ids[~np.isin(ids, real)][:5]
            raise SystemExit(
                f"{art.path}: {int((~np.isin(ids, real)).sum())} particle_ids are not in result.npz's real fine set (e.g. {bad.tolist()}) - artifact and result are not from the same source"
            )


def summary(art: FineArtifact, *, aspect_warn: float | None = None) -> dict:
    ok = art.delivered
    tgt = float(art.target_volume.sum())
    dem = art.demoted
    rej = art.refused & ~dem
    dem_material = (
        art.compensate_loss if art.compensate_loss is not None else art.target_volume
    )[dem]
    out: dict = {
        "path": str(art.path),
        "kind": art.kind,
        "basis": art.basis,
        "n": int(art.n),
        "n_delivered": int(ok.sum()),
        "n_demoted_paste": int(dem.sum()),
        "n_refused": int(rej.sum()),
        "material_target_mm3": tgt,
        "material_delivered_mm3": float(art.volume[ok].sum()),
        "material_demoted_mm3": float(np.asarray(dem_material, float).sum()),
        "material_refused_mm3": float(art.target_volume[rej].sum()),
        "shortfall_mm3": float(
            np.maximum(art.target_volume[ok] - art.volume[ok], 0).sum()
        ),
        "demoted_material_source": "compensate_loss"
        if art.compensate_loss is not None
        else "target_volume (post-demotion: understates to 0)",
    }
    out["shortfall_pct"] = (
        100.0 * out["shortfall_mm3"] / out["material_delivered_mm3"]
        if out["material_delivered_mm3"] > 0
        else 0.0
    )
    if ok.any():
        e = np.abs(art.volume_error[ok])
        out["volume_error_pct"] = {
            "total": 100.0 * (art.volume[ok].sum() / art.target_volume[ok].sum() - 1.0),
            "abs_p50": float(np.median(e) * 100),
            "abs_p95": float(np.percentile(e, 95) * 100),
            "abs_max": float(e.max() * 100),
            "n_over_tol": int(
                (
                    art.volume_error[ok] < -float(art.extra.get("volume_tol") or 0.05)
                ).sum()
            ),
        }
        warn = float(
            aspect_warn
            if aspect_warn is not None
            else (art.extra or {}).get("aspect_max") or 3.0
        )
        out["aspect_gate"] = warn
        a = art.aspect[ok]
        n_unscored = int((~np.isfinite(a)).sum())
        a = a[np.isfinite(a)]
        out["aspect"] = {
            "n_scored": len(a),
            "n_unscored_native": n_unscored,
            "p50": float(np.median(a)) if len(a) else None,
            "p95": float(np.percentile(a, 95)) if len(a) else None,
            "max": float(a.max()) if len(a) else None,
            "n_over_3": int((a > 3.0).sum()),
            "n_over_10": int((a > 10.0).sum()),
            "n_over_warn": int((a > warn).sum()),
        }
        tr = art.thin_ratio[ok]
        if np.isfinite(tr).any():
            out["room_thin_ratio"] = {
                "min": float(np.nanmin(tr)),
                "n_below_0.10": int((tr < 0.1).sum()),
            }
        elo, fla, form_src = effective_form_ratios(art)
        out["form_ratios_source"] = form_src
        ok_idx = np.flatnonzero(art.delivered)

        def _delivered(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr, float)
            return a[ok_idx] if len(a) == art.n else a

        for key, ach, tar in (
            ("sphericity", art.psi, art.target_psi),
            ("elongation", elo, art.target_elongation),
            ("flatness", fla, art.target_flatness),
        ):
            a, t = (_delivered(ach), _delivered(tar))
            if (
                len(a) != len(t)
                or not np.isfinite(a).all()
                or (not np.isfinite(t).all())
                or np.any(t <= 0)
            ):
                continue
            err = np.abs(a / t - 1.0) * 100.0
            out[key] = {
                "mean_pct": float(err.mean()),
                "p95_pct": float(np.percentile(err, 95)),
                "max_pct": float(err.max()),
                "target_mean": float(t.mean()),
                "actual_mean": float(a.mean()),
            }
        res = np.where(
            ok,
            np.nan_to_num(np.asarray(art.residual, float), nan=np.inf, posinf=np.inf),
            np.nan,
        )
        if np.isfinite(res).any():
            rmax = float(np.nanmax(res))
            out["containment_residual_max_mm"] = rmax
            out["containment_ok"] = bool(rmax <= 1e-06)
            out["containment_rows_over_tol"] = int((res > 1e-06).sum())
            out["containment_note"] = (
                "max over DELIVERED rows only; refused rows carry inf by design and are excluded"
            )
    return out


def load_report(carve_dir: Path) -> dict:
    d = Path(carve_dir)
    rep = d / "fine_delivery_report.json"
    if rep.exists():
        try:
            j = json.loads(rep.read_text())
        except json.JSONDecodeError:
            j = {}
        if "compensate" in j or j:
            return j
    legacy = d / "carve_report.json"
    if legacy.exists():
        try:
            return json.loads(legacy.read_text()).get("fine") or {}
        except json.JSONDecodeError:
            return {}
    return {}
