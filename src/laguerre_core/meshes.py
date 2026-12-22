"""Stream one final particle mesh at a time in world coordinates (mm)."""

import json
import numpy as np
import pandas as pd
import trimesh


def particles(root):
    d = root / "delivery"
    with np.load(d / "result.npz") as z:
        rot = z["body_rot"]
    w = pd.read_csv(root / "inputs/sampling_table.csv", usecols=["W_sieve"]).W_sieve
    with np.load(d / "carve/enhanced_packing_carve.npz") as z:
        v, f = z["surface_verts"], z["surface_faces"]
        a, b = z["surface_vptr"], z["surface_fptr"]
        for i, (pid, c, r) in enumerate(
            zip(np.flatnonzero(w >= 2.36), z["centroids"], rot, strict=True)
        ):
            yield int(pid), v[a[i] : a[i + 1]] @ r.T + c, f[b[i] : b[i + 1]] - a[i]
    with np.load(d / "carve/fine_bodies.npz") as z:
        native = {int(i): k for k, i in enumerate(z["native_indices"])}
        v, f = z["native_vertices"], z["native_faces"]
        a, b = z["native_vptr"], z["native_fptr"]
        uv, faces = z["icosphere_vertices"], z["icosphere_faces"]
        for i, (pid, c, r, rad) in enumerate(
            zip(
                z["particle_ids"],
                z["centroids"],
                z["rotations"],
                z["radii"],
                strict=True,
            )
        ):
            if i in native:
                k = native[i]
                yield int(pid), v[a[k] : a[k + 1]], f[b[k] : b[k + 1]]
            else:
                yield int(pid), (uv * rad[:, None]) @ r.T + c, faces


def export(root, out, fmt):
    out.mkdir(parents=True)
    targets = pd.read_csv(root / "inputs/sampling_table.csv").target_volume.to_numpy()
    box = json.loads((root / "case.json").read_text())["domain_mm"]
    seen = set()
    total = 0.0
    for pid, v, f in particles(root):
        m = trimesh.Trimesh(vertices=v, faces=f, process=False)
        if m.volume < 0:
            m.invert()
        if (
            pid in seen
            or not m.is_volume
            or v.min() < -1e-5
            or v.max() > box + 1e-5
            or abs(m.volume / targets[pid] - 1) > 0.05
        ):
            raise ValueError(f"颗粒 {pid} 的网格、位置或体积不合格，导出未完成。")
        seen.add(pid)
        total += m.volume
        m.export(out / f"grain_{pid:06d}.{fmt}")
    if len(seen) != len(targets) or abs(total / targets.sum() - 1) > 0.001:
        raise ValueError("导出总量不匹配。")
    result = dict(particles=len(seen), volume_mm3=total, format=fmt, units="mm")
    (out / "manifest.json").write_text(json.dumps(result, indent=2))
    print(out, result)
