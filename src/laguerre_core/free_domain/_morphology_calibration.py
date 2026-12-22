from __future__ import annotations
from dataclasses import dataclass
import numpy as np

__all__ = ["MorphologyTextureControl", "resolve_texture_amplitude"]


@dataclass(frozen=True)
class MorphologyTextureControl:
    mode: str = "fixed"
    base_amplitude: float = 0.1
    reference_mtd_over_r: float = 0.042
    exponent: float = 0.75
    amplitude_min: float = 0.03
    amplitude_max: float = 0.22

    def validate(self) -> None:
        if self.mode not in {"fixed", "mtd_amplitude"}:
            raise ValueError(f"unknown morphology texture control mode: {self.mode!r}")
        if not np.isfinite(self.base_amplitude) or self.base_amplitude < 0.0:
            raise ValueError("base_amplitude must be finite and non-negative")
        if (
            not np.isfinite(self.reference_mtd_over_r)
            or self.reference_mtd_over_r <= 0.0
        ):
            raise ValueError("reference_mtd_over_r must be finite and positive")
        if not np.isfinite(self.exponent) or self.exponent < 0.0:
            raise ValueError("exponent must be finite and non-negative")
        if not 0.0 <= self.amplitude_min <= self.amplitude_max:
            raise ValueError("amplitude bounds must satisfy 0 <= min <= max")


def resolve_texture_amplitude(
    target_mtd_over_r: float | None, control: MorphologyTextureControl | None = None
) -> tuple[float, dict[str, float | str | bool]]:
    cfg = control or MorphologyTextureControl()
    cfg.validate()
    q = None if target_mtd_over_r is None else float(target_mtd_over_r)
    available = q is not None and np.isfinite(q) and (q > 0.0)
    if cfg.mode == "fixed" or not available:
        amplitude = float(
            np.clip(cfg.base_amplitude, cfg.amplitude_min, cfg.amplitude_max)
        )
        return (
            amplitude,
            {
                "amplitude_control": cfg.mode,
                "amplitude_target_available": bool(available),
                "target_mtd_over_r": float(q)
                if q is not None and np.isfinite(q)
                else np.nan,
                "reference_mtd_over_r": float(cfg.reference_mtd_over_r),
                "amplitude_exponent": float(cfg.exponent),
                "amplitude_clipped": bool(amplitude != cfg.base_amplitude),
            },
        )
    raw = cfg.base_amplitude * (q / cfg.reference_mtd_over_r) ** cfg.exponent
    amplitude = float(np.clip(raw, cfg.amplitude_min, cfg.amplitude_max))
    return (
        amplitude,
        {
            "amplitude_control": cfg.mode,
            "amplitude_target_available": True,
            "target_mtd_over_r": q,
            "reference_mtd_over_r": float(cfg.reference_mtd_over_r),
            "amplitude_exponent": float(cfg.exponent),
            "amplitude_raw": float(raw),
            "amplitude_clipped": bool(amplitude != raw),
        },
    )
