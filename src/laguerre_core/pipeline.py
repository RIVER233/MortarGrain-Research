from __future__ import annotations
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from laguerre_core.paths import CONFIG_ROOT, PACKAGE_ROOT

FROZEN_ENV = {"LOGURU_LEVEL": "INFO"}
STAGES = ("solve", "carve", "audit")


class CaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class Case:
    path: Path
    spec: dict[str, Any]
    out: Path
    seed: int
    phi: float
    domain_mm: float


def _run(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(FROZEN_ENV)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PACKAGE_ROOT.parent), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(PACKAGE_ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if proc.returncode != 0:
        raise CaseError(f"command failed ({proc.returncode}); see {log_path}")


def _python_module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def delivery_dir(case: Case) -> Path:
    return case.out / "delivery"


def audit(case: Case, table: Path) -> None:
    cmd = _python_module(
        "laguerre_core.chain.free_domain_audit",
        "--result",
        str(delivery_dir(case) / "result.npz"),
        "--run",
        str(case.out),
        "--table",
        str(table),
        "--out",
        str(delivery_dir(case)),
        "--box",
        str(case.domain_mm),
        "--seed",
        str(case.seed),
        "--obstacle-inflate",
        "1.0",
        "--volume-checkpoint",
        str(case.out / "inputs/seeds.npz"),
        "--surface-texture-dir",
        str(delivery_dir(case) / "carve"),
    )
    _run(cmd, case.out / "logs" / "audit.log")


import numpy as np
import pandas as pd

CASES = PACKAGE_ROOT / "cases"


def prepare(case):
    from laguerre_core.chain._solve_seeding import _film_field_table

    spec = case.spec
    root = case.out
    inp = root / "inputs"
    inp.mkdir(parents=True)
    (root / "csv").mkdir()
    name = spec.get("sampling")
    if name:
        with np.load(CASES / (name + ".npz")) as z:
            df = pd.DataFrame(dict(z))
    else:
        df = draw(spec)
    df["particle_id"] = df.index
    df["target_diameter"] = df.W_sieve
    df["D_eq"] = np.cbrt(6 * df.target_volume / np.pi)
    v = df.target_volume.values
    box = case.domain_mm
    f = spec["film"]
    law = "thickness_power" if f["beta"] or f["max_um"] else "flat"
    ff = _film_field_table(
        df, box, spec["water_cement_ratio"], f["min_um"], law, 2, f["beta"], f["max_um"]
    )
    t = ff.thickness_mm * 1000
    budget = box**3 - v.sum() / 0.743
    if (
        abs(ff.ept_demand_mm3.sum() - budget) > 1e-07 * box**3
        or t.min() < f["min_um"] - 1e-06
        or (f["max_um"] and t.max() > f["max_um"] + 1e-06)
    ):
        raise CaseError("浆体体积不足或超过膜厚约束，请调整体积分数或膜厚范围。")
    df["film_um"] = t
    df["film_volume_mm3"] = ff.ept_demand_mm3
    table = inp / "sampling_table.csv"
    df.to_csv(table, index=False)
    target = v + ff.ept_demand_mm3
    ids = pd.DataFrame(
        dict(
            global_particle_idx=df.index,
            particle_id=df.index,
            target_diameter=df.W_sieve,
            bare_target_volume=v,
            bare_equivalent_diameter=df.D_eq,
            target_volume=target,
            target_sphericity=df.Geometry_Sphericity,
            target_elongation=df.Geometry_Elongation,
            target_flatness=df.Geometry_Flatness,
        )
    )
    ids.to_csv(root / "csv" / f"{root.name}_per_particle.csv", index=False)
    n = len(df)
    m = spec["filler_cells"]
    coarse = int((df.W_sieve >= 2.36).sum())
    if not 0 < coarse < n:
        raise CaseError("需要同时包含筛宽 ≥ 2.36 mm 和 < 2.36 mm 的砂粒。")
    phi = v.sum() / box**3
    if abs(phi - case.phi) > 1e-05:
        raise CaseError("固定采样表的尺寸或体积分数不匹配。请使用自定义级配。")
    np.savez(
        inp / "seeds.npz",
        points=np.random.default_rng(case.seed).uniform(0, box, (n + m, 3)),
        is_real=np.arange(n + m) < n,
        target_volumes=np.r_[target, np.full(m, (box**3 - target.sum()) / m)],
        diameters=df.W_sieve,
    )
    report = dict(
        particles=n,
        coarse=coarse,
        fine=n - coarse,
        cells=n - coarse + m,
        phi=phi,
        phi_star=ff.phi_star,
        film_mm3=budget,
        film_um_min_median_max=np.percentile(t, [0, 50, 100]).tolist(),
    )
    (root / "parameters.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return table


def draw(spec):
    g = spec["grading"]
    w = np.asarray(g["sieve_mm"], float)
    if "n" in g:
        p = w ** g["n"]
        p = 100 * (p - p[-1]) / (p[0] - p[-1])
    else:
        p = np.asarray(g["passing_pct"], float)
    rng = np.random.default_rng(spec["seed"])
    with np.load(CASES / "C4.npz") as z:
        pool = pd.DataFrame(dict(z))
    pieces = []
    for hi, lo, amount in zip(
        w, w[1:], -np.diff(p) * spec["domain_mm"] ** 3 * spec["phi"] / 100
    ):
        if amount <= 0:
            continue
        sub = pool[(pool.W_sieve >= lo) & (pool.W_sieve < hi)]
        if sub.empty:
            raise CaseError("筛档内缺少可用形态，请扩大筛档。")
        for attempt in range(100):
            rows = sub.iloc[
                rng.integers(
                    len(sub), size=int(1.3 * amount / sub.target_volume.mean()) + 32
                )
            ]
            total = rows.target_volume.cumsum().values
            count = np.argmin(abs(total - amount)) + 1
            scale = np.cbrt(amount / total[count - 1])
            a = rows.iloc[:count].copy()
            if a.W_sieve.min() * scale >= lo and a.W_sieve.max() * scale < hi:
                break
        else:
            raise CaseError("筛档体积无法闭合，请扩大试件或调整级配。")
        a[["W_sieve", "D_eq", "Surface_MTD"]] *= scale
        a.target_volume *= scale**3
        pieces.append(a)
    return pd.concat(pieces, ignore_index=True)
