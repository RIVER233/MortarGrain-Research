from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Any

_PROVENANCE_KEYS: tuple[str, ...] = (
    "wc",
    "mode",
    "basis",
    "phi_star",
    "t_min_um",
    "t_median_um",
    "t_max_um",
    "alpha",
    "capped",
    "texture_reserve_um",
    "extra_clearance_um",
    "reserve_um_min",
    "reserve_um_median",
    "reserve_um_max",
    "min_normal_clearance_um",
)
_BASIS_EXTRA = "report.json::film_field.extra_clearance_um"
_BASIS_RESERVE = "report.json::film_field.reserve_um_median"
_BASIS_CLI = "cli --film (film field off)"
_BASIS_FALLBACK = "cli --film (film field present but no usable effective clearance)"


def _finite_positive(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out) or out <= 0.0:
        return None
    return out


def film_field_provenance(film_field: dict | None) -> dict | None:
    if not film_field:
        return None
    out = {k: film_field[k] for k in _PROVENANCE_KEYS if film_field.get(k) is not None}
    return out or None


def resolve_film_gate(cli_film_mm: float, film_field: dict | None = None) -> dict:
    scalar = float(cli_film_mm)
    prov = film_field_provenance(film_field)
    if not film_field:
        return {
            "gate_mm": scalar,
            "basis": _BASIS_CLI,
            "scalar_cli_mm": scalar,
            "field_active": False,
            "provenance": None,
        }
    extra = _finite_positive(film_field.get("extra_clearance_um"))
    if extra is not None:
        return {
            "gate_mm": extra * 0.001,
            "basis": _BASIS_EXTRA,
            "scalar_cli_mm": scalar,
            "field_active": True,
            "provenance": prov,
        }
    reserve = _finite_positive(film_field.get("reserve_um_median"))
    if reserve is not None:
        return {
            "gate_mm": reserve * 0.001,
            "basis": _BASIS_RESERVE,
            "scalar_cli_mm": scalar,
            "field_active": True,
            "provenance": prov,
        }
    return {
        "gate_mm": scalar,
        "basis": _BASIS_FALLBACK,
        "scalar_cli_mm": scalar,
        "field_active": False,
        "provenance": prov,
    }


def load_film_field(*candidates: Path | str | None) -> dict | None:
    for cand in candidates:
        if not cand:
            continue
        p = Path(cand)
        if p.is_dir():
            p = p / "report.json"
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        ff = raw.get("film_field") if isinstance(raw, dict) else None
        if isinstance(ff, dict) and ff:
            return ff
    return None
