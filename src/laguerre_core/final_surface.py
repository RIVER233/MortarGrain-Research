from pathlib import Path
import numpy as np


def load_delivered_coarse(run_dir):
    base = Path(run_dir)
    with (
        np.load(base / "result.npz") as result,
        np.load(base / "carve/enhanced_packing_carve.npz") as z,
    ):
        vertices = z["surface_verts"].copy()
        ptr = z["surface_vptr"]
        for i, (r, c) in enumerate(
            zip(result["body_rot"], z["centroids"], strict=True)
        ):
            part = vertices[ptr[i] : ptr[i + 1]]
            part[:] = part @ r.T + c
        return dict(
            verts=vertices, vptr=ptr, faces=z["surface_faces"], fptr=z["surface_fptr"]
        )
