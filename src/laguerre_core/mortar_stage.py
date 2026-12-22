"""Run one mortar operation using the public solver and surface functions."""

import sys, json
from pathlib import Path
from laguerre_core.paths import PACKAGE_ROOT


def main():
    stage, folder = sys.argv[1:]
    run = Path(folder)
    out = run / "delivery"
    table = run / "inputs/sampling_table.csv"
    cfg = json.loads((run / "case.json").read_text())
    f = cfg["film"]
    if stage == "solve":
        from laguerre_core.chain.free_domain_run import solve
        from laguerre_core.chain._solve_cli import SolveConfig

        out.mkdir()
        (out / "run.json").write_text(json.dumps({"config": {"box": cfg["domain_mm"]}}))
        solve(
            SolveConfig(
                run=run,
                table=table,
                out=out,
                volume_checkpoint=run / "inputs/seeds.npz",
                box=cfg["domain_mm"],
                obstacle_inflate=1.0,
                hull_vertices=92,
                hull_source="synth",
                synth_library_dir=str(
                    PACKAGE_ROOT
                    / "data/Synthetic_Library/Voronoi_Affine_Faceted_Coarse_v3"
                ),
                hull_restarts=5,
                hull_max_batches=400,
                hull_orient_tries=4,
                box_mode="solid",
                film_field_wc=cfg["water_cement_ratio"],
                film_t_min_um=f["min_um"],
                film_regime="flat",
                film_alloc="thickness_power" if f["beta"] or f["max_um"] else "flat",
                film_alloc_beta=f["beta"],
                film_alloc_t_max_um=f["max_um"],
                coarse_surface_mesh=None,
                seed=cfg["solve_seed"],
                stages=16,
                stages_explicit=True,
                max_stage_iter_explicit=True,
                max_stage_iter=100,
                tess_threads=-1,
                restarts=6,
                piece_rebalance=False,
                target_room="physical",
                room_basis="material",
                room_texture_target="mtd",
                virtual_cells=True,
                auto_params=True,
            )
        )
    elif stage == "carve":
        from laguerre_core.chain._carve_stage import carve_stage

        carve_stage(
            out / "result.npz",
            run,
            out,
            seed=cfg["seed"],
            fine=True,
            table=table,
            film_mm=f["min_um"] / 1000,
            obstacles_omega=True,
            carve_base="in_cell",
            bilateral_anchor_gain_cap=4.0,
            bilateral_positive_cap=0.2,
            room_target="physical",
            texture_target="mtd",
            room_anchor_iters=1,
            tess_threads=-1,
        )
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
