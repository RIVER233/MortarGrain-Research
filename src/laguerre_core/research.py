"""Sand packing research commands."""

import argparse, hashlib, json, sys, platform, subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from laguerre_core import __version__
from laguerre_core.pipeline import Case, CaseError, CASES, prepare, audit, _run


def read(path):
    return path.read_text(encoding="utf-8-sig")


def obj(path):
    return json.loads(read(path))


def save(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def require(value, text):
    if not value:
        raise CaseError(text)


def validate(s):
    def number(v):
        return type(v) in (int, float) and np.isfinite(v)

    def keys(d, fields):
        require(
            isinstance(d, dict) and set(d) == set(fields.split()),
            f"请核对字段，应为 {fields}",
        )

    keys(
        s,
        "domain_mm phi seed solve_seed water_cement_ratio film filler_cells out "
        + ("sampling" if "sampling" in s else "grading"),
    )
    require(
        number(s["phi"])
        and 0 < s["phi"] < 0.743
        and number(s["domain_mm"])
        and s["domain_mm"] > 0,
        "请核对尺寸与体积分数。",
    )
    require(
        number(s["water_cement_ratio"]) and s["water_cement_ratio"] > 0,
        "水灰比须为正数。",
    )
    require(isinstance(s["out"], str) and s["out"].strip(), "请填写输出目录。")
    for k in ("seed", "solve_seed", "filler_cells"):
        require(
            type(s[k]) is int
            and 0 <= s[k] < 2**32
            and (k != "filler_cells" or s[k] > 0),
            f"{k} 数值无效。",
        )
    f = s["film"]
    keys(f, "beta min_um max_um")
    require(
        number(f["beta"])
        and f["beta"] >= 0
        and number(f["min_um"])
        and f["min_um"] > 0
        and (f["max_um"] is None or number(f["max_um"]) and f["max_um"] > f["min_um"]),
        "请检查膜厚上下限和指数。",
    )
    if "sampling" in s:
        name = s["sampling"]
        require(name in ("C1", "C3", "C4"), "固定表可选 C1、C3 或 C4，C2 共用 C1 表。")
        require(
            s["domain_mm"] == 20 and s["phi"] == obj(CASES / (name + ".json"))["phi"],
            "固定表保持原尺寸和体积分数。修改级配请从 custom 开始。",
        )
    else:
        g = s["grading"]
        keys(g, "sieve_mm n" if "n" in g else "sieve_mm passing_pct")
        w = g["sieve_mm"]
        require(
            isinstance(w, list)
            and len(w) >= 2
            and all(number(x) for x in w)
            and 4.75 >= w[0] > 2.36 > w[-1] >= 0.15
            and np.all(np.diff(w) < 0),
            "筛孔须递减、在 0.15–4.75 mm 内且跨越 2.36 mm。",
        )
        if "n" in g:
            require(number(g["n"]) and g["n"] > 0, "Fuller 指数须为正数。")
        else:
            p = g["passing_pct"]
            require(
                isinstance(p, list)
                and len(p) == len(w)
                and all(number(x) for x in p)
                and p[0] == 100
                and p[-1] == 0
                and np.all(np.diff(p) <= 0),
                "通过率须从 100 递减到 0，与筛孔一一对应。",
            )


FILES = [
    "case.json",
    "parameters.json",
    "inputs/sampling_table.csv",
    "inputs/seeds.npz",
    "delivery/result.npz",
    "delivery/report.json",
    "delivery/audit.json",
    "delivery/carve/fine_delivery_report.json",
    "delivery/carve/fine_bodies.npz",
    "delivery/carve/enhanced_packing_carve.npz",
]


def fingerprint(root):
    result = {}
    for name in FILES:
        with (root / name).open("rb") as fh:
            result[name] = hashlib.file_digest(fh, "sha256").hexdigest()
    return dict(version=__version__, files=result)


def residual(v, t):
    require(
        v.ndim == 1
        and v.shape == t.shape
        and len(t) > 0
        and np.isfinite(t).all()
        and np.isfinite(v).all()
        and (t > 0).all()
        and (v > 0).all(),
        "胞元体积无效。",
    )
    e = np.abs(v - t)
    return float(np.sqrt(np.mean((e / t) ** 2))), int(
        np.sum((e / t > 1e-3) & (e > 1e-3))
    )


def verify(root):
    s = obj(root / "case.json")
    validate(s)
    d = root / "delivery"
    a = obj(d / "audit.json")
    r = obj(d / "report.json")
    b = obj(d / "carve/fine_delivery_report.json")
    p = obj(root / "parameters.json")
    table = pd.read_csv(root / "inputs/sampling_table.csv")
    coarse = table.W_sieve >= 2.36
    with np.load(d / "result.npz") as z:
        v, t = z["free_volume"], z["target"]
        rms, bad = residual(v, t)
        num = len(z["body_center"])
        virtual = int(z["is_virtual"].sum())
    with np.load(d / "carve/fine_bodies.npz") as z:
        ids = z["particle_ids"]
        fine_v = z["volume"]
    with np.load(d / "carve/enhanced_packing_carve.npz") as z:
        count = len(z["centroids"])
        require(
            len(z["surface_vptr"]) == count + 1 and len(z["surface_faces"]) > 0,
            "粗粒网格不完整。",
        )
    actual = a["phases"]["delivered"]["delivered_aggregate_fraction_bare"]
    film = r["film_field"]
    require(
        np.allclose(table.film_volume_mm3.sum(), p["film_mm3"], rtol=1e-8)
        and (table.film_um >= s["film"]["min_um"] - 1e-6).all(),
        "浆体分配未闭合。",
    )
    f = s["film"]
    if f["max_um"] is not None:
        require(table.film_um.max() <= f["max_um"] + 1e-6, "超过膜厚上限。")
    if f["beta"] or f["max_um"]:
        require(
            film["alloc_beta"] == f["beta"] and film["alloc_t_max_um"] == f["max_um"],
            "膜厚参数不一致。",
        )
    gates = dict(
        solved=r["status"] == "solved",
        rms=rms <= 1e-4,
        joint=bad == 0,
        closure=abs(v.sum() / t.sum() - 1) <= 1e-4,
        counts=(
            num == count == p["coarse"] == coarse.sum()
            and virtual == s["filler_cells"]
            and len(t) == p["cells"]
            and len(ids) == b["n_delivered_total"] == p["fine"]
            and np.array_equal(np.sort(ids), np.flatnonzero(~coarse))
        ),
        particles=(
            b["accounting_ok"]
            and not b["n_refused"]
            and np.isfinite(fine_v).all()
            and (fine_v > 0).all()
        ),
        containment=a["morphology_fine_delivery"]["containment_ok"],
        gap=a["film"]["fine_body_min_gap_ok"] and a["film"]["body_body_min_gap_ok"],
        film=abs(film["budget_mm3"] - p["film_mm3"]) < 1e-5
        and abs(film["closure_rel"]) < 1e-6
        and film["film_alloc"]
        == ("thickness_power" if s["film"]["beta"] or s["film"]["max_um"] else "flat"),
        phases=a["phases"]["ok"] and a["phases"]["three_phase_ok"],
        phi=abs(actual / s["phi"] - 1) < 1e-3,
    )
    return dict(
        passed=all(gates.values()),
        gates={k: bool(x) for k, x in gates.items()},
        particles=count + len(ids),
        fine=len(ids),
        coarse=count,
        cells=len(t),
        rms_relative=rms,
        joint_violations=bad,
        phi=actual,
        fallback=b["n_demoted"],
    )


def checked(root):
    require((root / "complete.json").is_file(), "结果尚未完成，缺少 complete.json。")
    require(
        obj(root / "complete.json") == fingerprint(root),
        "文件已变化或版本不匹配，请使用新目录重新计算。",
    )
    result = verify(root)
    print(json.dumps(result, indent=2))
    require(result["passed"], "验收未通过。")


def run(args):
    path = Path(args.case)
    if args.case in EXAMPLES:
        path = CASES / (args.case + ".json")
    s = obj(path)
    validate(s)
    root = Path(args.out or s["out"]).expanduser().resolve()
    if root.exists():
        require(
            args.force,
            "目录已存在。请用 --out 新目录，或 --force 保留旧结果并另建目录。",
        )
        root = root.with_name(
            root.name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        )
    root.mkdir(parents=True)
    s["out"] = str(root)
    save(root / "case.json", s)
    print(root, flush=True)
    case = Case(path, s, root, s["seed"], s["phi"], s["domain_mm"])
    t = prepare(case)
    if args.action == "prepare":
        return
    for stage in ("solve", "carve"):
        print(
            {"solve": "[1/3] 求解胞元体积", "carve": "[2/3] 生成砂粒表面"}[stage],
            root / "logs" / f"{stage}.log",
            flush=True,
        )
        _run(
            [sys.executable, "-m", "laguerre_core.mortar_stage", stage, str(root)],
            root / "logs" / f"{stage}.log",
        )
    print("[3/3] 核对体积、几何与粒数", flush=True)
    audit(case, t)
    result = verify(root)
    save(root / "summary.json", result)
    print(json.dumps(result, indent=2))
    require(result["passed"], "验收未通过，详见 summary.json。")
    save(root / "complete.json", fingerprint(root))


EXAMPLES = ["smoke", "custom", "C1", "C2", "C3", "C4"]


def main():
    p = argparse.ArgumentParser(prog="laguerre", description="砂浆骨料堆积研究")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="检查环境")
    e = sub.add_parser("example", help="复制配置文件")
    e.add_argument("name", choices=EXAMPLES)
    e.add_argument("--out", type=Path)
    for verb, text in [("prepare", "只生成粒表与膜厚预算"), ("run", "生成并验收")]:
        q = sub.add_parser(verb, help=text)
        q.add_argument("case", help="案例名或 JSON 路径")
        q.add_argument("--out")
        q.add_argument(
            "--force", action="store_true", help="保留已有目录，用新目录重算"
        )
    for verb, text in [("check", "核验完整结果"), ("export", "导出逐粒网格")]:
        q = sub.add_parser(verb, help=text)
        q.add_argument("folder", type=Path)
        if verb == "export":
            q.add_argument("--out", type=Path)
            q.add_argument("--format", choices=["stl", "obj", "ply"], default="stl")
    a = p.parse_args()
    try:
        if a.action == "doctor":
            import ctypes, trimesh, manifold3d
            from laguerre_core.packing.solver_core.geometry.domain_geometry import (
                domain_volume,
            )
            from laguerre_core.chain import (
                _carve_stage,
                free_domain_run,
                free_domain_audit,
            )
            from laguerre_core.paths import PACKAGE_ROOT

            require(
                platform.system() == "Linux"
                and platform.machine() == "x86_64"
                and sys.version_info[:2] == (3, 12),
                "需要 Linux x86_64 和 Python 3.12。",
            )
            from laguerre_core.tessellation.tessellation_backend import (
                _load_geogram_module,
            )

            _load_geogram_module()
            for lib in sorted(PACKAGE_ROOT.glob("*/*.so")):
                ctypes.CDLL(str(lib))
            for k in EXAMPLES:
                validate(obj(CASES / (k + ".json")))
            print("laguerre", __version__, "环境检查通过")
        elif a.action == "example":
            dst = a.out or Path(a.name + ".json")
            with dst.open("x", encoding="utf8") as fd:
                fd.write(read(CASES / (a.name + ".json")))
            print(dst)
        elif a.action in ("prepare", "run"):
            run(a)
        else:
            checked(a.folder)
            if a.action == "export":
                from laguerre_core.meshes import export

                export(a.folder, a.out or a.folder / "particles", a.format)
        return 0
    except Exception as exc:
        print(f"未通过 | {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
