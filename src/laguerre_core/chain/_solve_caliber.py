from __future__ import annotations
import numpy as np
import pandas as pd


def film_diameters(table: pd.DataFrame) -> np.ndarray:
    if "target_volume" not in table.columns:
        return np.asarray(table["target_diameter"], dtype=float)
    d = (6.0 * np.asarray(table["target_volume"], dtype=float) / np.pi) ** (1.0 / 3.0)
    if "D_eq" in table.columns:
        d_col = np.asarray(table["D_eq"], dtype=float)
        if (
            d_col.shape != d.shape
            or not np.isfinite(d_col).all()
            or np.max(np.abs(d_col - d)) > 1e-09
        ):
            raise SystemExit(
                "sampling-table D_eq disagrees with target_volume - the film-field area caliber is not trustworthy; refusing to continue"
            )
    return d


def table_rows_from_slots(
    table: pd.DataFrame, slots, *, label: str = "ids"
) -> np.ndarray:
    rows = np.asarray(slots, dtype=np.int64)
    if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= len(table)):
        raise SystemExit(
            f"{label} is outside the sampling-table row range 0..{len(table) - 1} - not a row index; refusing to attach by position"
        )
    return rows


def particle_ids_from_rows(table: pd.DataFrame, rows) -> np.ndarray:
    return np.asarray(table["particle_id"], dtype=np.int64)[
        np.asarray(rows, dtype=np.int64)
    ]


def _room_coating_from_film(
    table, fine_ids, fine_mask, cfg
) -> tuple[np.ndarray | None, float | None]:
    mode = str(getattr(cfg, "room_coating", "itz"))
    if mode == "off":
        return (None, None)
    if cfg.film_field_wc is None:
        raise SystemExit(
            "`--room-coating film` requires `--film-field-wc`: without it there is no per-particle film thickness; refusing to substitute a constant (pass wc, or set `--room-coating off` explicitly)"
        )
    from laguerre_core.free_domain._film_field import film_field

    d = film_diameters(table)
    psi = (
        np.asarray(table["Geometry_Sphericity"], dtype=float)
        if "Geometry_Sphericity" in table.columns
        else np.ones_like(d)
    )
    v = np.asarray(table["target_volume"], dtype=float)
    f = film_field(
        d,
        psi,
        wc=float(cfg.film_field_wc),
        packing=float(v.sum() / float(cfg.box) ** 3),
        domain_volume_mm3=float(cfg.box) ** 3,
        bare_volumes_mm3=v,
        flat=str(cfg.film_regime) == "flat",
        t_min_um=getattr(cfg, "film_t_min_um", None),
        alloc=str(getattr(cfg, "film_alloc", "flat")),
        alloc_n=float(getattr(cfg, "film_alloc_n", 2.0)),
        alloc_beta=float(getattr(cfg, "film_alloc_beta", float("nan"))),
        alloc_t_max_um=getattr(cfg, "film_alloc_t_max_um", None),
    )
    t = np.maximum(np.asarray(f.thickness_mm, float), float(f.t_min_mm))
    if mode == "itz":
        t = np.full_like(t, float(f.t_min_mm))
    ser = pd.Series(t, index=np.asarray(table["particle_id"], dtype=np.int64))
    out = ser.reindex(np.asarray(fine_ids)[np.asarray(fine_mask, bool)]).to_numpy(float)
    if not np.isfinite(out).all():
        raise SystemExit(
            f"the minimum paste coating needs a sampling-table row for every fine particle_id (a missing row means refusing to continue, not a zero coating)"
        )
    return (out, float(f.t_min_mm))


def _film_hard_floor(cfg, t_min_mm: float | None) -> float | None:
    if t_min_mm is None:
        return None
    opt = getattr(cfg, "room_film_min_um", None)
    return float(t_min_mm) if opt is None else float(opt) / 1000.0
