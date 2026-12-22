from __future__ import annotations
import numpy as np


def mesh_measure(vertices, faces):
    v = np.asarray(vertices, float)
    tri = (v - v.mean(axis=0))[np.asarray(faces, np.int64)]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    volume = abs(float(np.einsum("ij,ij->", tri[:, 0], cross))) / 6.0
    return (volume, float(np.linalg.norm(cross, axis=1).sum()) / 2.0)


def _manifold(vertices, faces):
    import manifold3d as m

    solid = m.Manifold(
        m.Mesh64(
            np.array(vertices, np.float64, order="C", copy=True),
            np.array(faces, np.uint64, order="C", copy=True),
        )
    )
    if solid.status() != m.Error.NoError:
        raise RuntimeError(f"Invalid closed particle mesh: {solid.status()}")
    return solid


def _free_cell(rooms, cell):
    import manifold3d as m
    from laguerre_core.free_domain._fine_delivery import cell_meets_body

    vv, _, nn, dd = rooms.hull(cell)
    origin = np.asarray(vv, float).mean(axis=0)
    domain = m.Manifold.hull_points(np.asarray(vv, float) - origin)
    for on, od, ov in (
        rooms.obs_groups[cell] or [] if rooms.obs_groups is not None else []
    ):
        if cell_meets_body(nn, dd, on, od, cell_verts=vv, body_wv=ov):
            domain = domain - m.Manifold.hull_points(np.asarray(ov, float) - origin)
    if domain.status() != m.Error.NoError:
        raise RuntimeError(f"Free-cell Boolean operation failed: {domain.status()}")
    return (domain, origin)


def certify_mesh(rooms, cell, vertices, faces):
    import manifold3d as m

    vv, _, nn, dd = rooms.hull(cell)
    vertices = np.asarray(vertices, float)
    residual = float((vertices @ np.asarray(nn).T - dd).max())
    if residual > 1e-08:
        return (False, residual)
    origin = np.asarray(vv, float).mean(axis=0)
    solid = _manifold(vertices - origin, faces)
    tol = max(1e-12, solid.volume() * 1e-10)
    for _on, _od, ov in (
        rooms.obs_groups[cell] or [] if rooms.obs_groups is not None else []
    ):
        overlap = solid ^ m.Manifold.hull_points(np.asarray(ov, float) - origin)
        if overlap.status() != m.Error.NoError:
            raise RuntimeError(
                f"Particle containment Boolean operation failed: {overlap.status()}"
            )
        if overlap.volume() > tol:
            return (False, residual)
    return (True, residual)


def normalize_certified_mesh(rooms, cell, target, vertices, faces, anchor):
    volume, _area = mesh_measure(vertices, faces)
    if volume <= 0:
        return None
    vertices = np.asarray(anchor) + (np.asarray(vertices) - anchor) * (
        target / volume
    ) ** (1 / 3)
    certified, residual = certify_mesh(rooms, cell, vertices, faces)
    if not certified:
        return None
    return (
        vertices,
        np.asarray(faces, np.int64),
        {
            "source": "radial_free_cell",
            "amplitude": 0.0,
            "residual_mm": residual,
            "volume_mm3": mesh_measure(vertices, faces)[0],
            "components": 1,
        },
    )


def improve_anisotropic_mesh(rooms, cell, got, target_e, target_f, target_psi=None):
    from scipy.optimize import minimize
    from laguerre_core.geometry.morphology_metrics import (
        compute_surface_covariance,
        compute_target_form_ratios,
    )

    vertices, faces, original_info = got
    best = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    info = dict(original_info)
    target = np.asarray([target_e, target_f], float)
    if not np.isfinite(target).all() or np.any(target < 1.0):
        raise ValueError("Fallback form targets must be finite and at least one")
    volume = mesh_measure(best, faces)[0]
    values = np.asarray(compute_target_form_ratios(best, faces))
    initial = values.copy()
    errors = np.abs(values / target - 1)
    nn, dd = (np.asarray(x, float) for x in rooms.hull(cell)[2:])
    territory = None
    if "donor_cell" in info:
        from scipy.spatial import ConvexHull

        own, origin = _free_cell(rooms, cell)
        extra, extra_origin = _free_cell(rooms, int(info["donor_cell"]))
        territory = own + extra.translate(extra_origin - origin)
        union_verts = np.vstack(
            [rooms.hull(cell)[0], rooms.hull(int(info["donor_cell"]))[0]]
        )
        hull = ConvexHull(union_verts)
        nn, dd = (hull.equations[:, :3], -hull.equations[:, 3])
    accepted = 0
    attempts = 0
    for _ in range(2):
        center = best.mean(axis=0)
        local = best - center
        axes = np.linalg.eigh(compute_surface_covariance(local, faces))[1]
        extents = np.ptp(local @ axes, axis=0)
        axes = axes[:, np.argsort(extents)[::-1]]
        correction = np.array(
            [
                target[0] * target[1] / (values[0] * values[1]),
                target[1] / values[1],
                1.0,
            ]
        )
        log_scale = np.log(correction)
        log_scale -= log_scale.mean()
        found = False
        for step in (1.0, 0.5, 0.25, 0.125):
            attempts += 1
            scales = np.exp(step * log_scale)
            trial = local @ axes * scales @ axes.T + center
            slack = dd - (trial @ nn.T).max(axis=0)
            if slack.min() < -1e-09:
                result = minimize(
                    lambda shift: 0.5 * float(shift @ shift),
                    np.zeros(3),
                    jac=lambda shift: shift,
                    method="SLSQP",
                    constraints={
                        "type": "ineq",
                        "fun": lambda shift, limit=slack: limit - nn @ shift,
                        "jac": lambda shift: -nn,
                    },
                    options={"maxiter": 32, "ftol": 1e-14},
                )
                if not result.success or np.min(slack - nn @ result.x) < -1e-08:
                    continue
                trial += result.x
            next_values = np.asarray(
                compute_target_form_ratios(trial - trial.mean(axis=0), faces)
            )
            next_errors = np.abs(next_values / target - 1)
            if (
                next_errors.sum() >= errors.sum() - 1e-08
                or next_errors.max() > errors.max() + 1e-08
            ):
                continue
            next_volume, area = mesh_measure(trial, faces)
            if abs(next_volume / volume - 1) > 1e-09:
                continue
            if target_psi is not None:
                old_volume, old_area = mesh_measure(best, faces)
                old_psi = np.cbrt(36 * np.pi * old_volume**2) / old_area
                next_psi = np.cbrt(36 * np.pi * next_volume**2) / area
                if (
                    abs(next_psi / target_psi - 1)
                    > abs(old_psi / target_psi - 1) + 0.01
                ):
                    continue
            if territory is None:
                certified, residual = certify_mesh(rooms, cell, trial, faces)
            else:
                solid = _manifold(trial - origin, faces)
                outside = solid - territory
                certified = (
                    outside.status().name == "NoError"
                    and outside.volume() <= max(1e-12, volume * 1e-10)
                )
                transferred = (solid - own).volume()
                certified &= transferred <= original_info[
                    "transferred_volume_mm3"
                ] + max(1e-12, volume * 1e-10)
                residual = 0.0
            if not certified:
                continue
            best, values, errors = (trial, next_values, next_errors)
            info["residual_mm"] = residual
            if territory is not None:
                info["transferred_volume_mm3"] = transferred
                info["original_slice_width_mm"] = original_info.get("slice_width_mm")
                info["slice_width_mm"] = None
            accepted += 1
            found = True
            break
        if not found or errors.max() < 0.0001:
            break
    if original_info["source"] == "native_free_cell":
        free, free_origin = _free_cell(rooms, cell)
        parts = free.decompose()
        component = max(parts, key=lambda part: part.volume()) if parts else None
        if component is not None and component.volume() >= volume * (1 - 1e-10):
            mesh = component.to_mesh64()
            comp_v = np.asarray(mesh.vert_properties)[:, :3] + free_origin
            comp_f = np.asarray(mesh.tri_verts, np.int64)
            normalized = normalize_certified_mesh(
                rooms, cell, volume, comp_v, comp_f, comp_v.mean(axis=0)
            )
            if normalized is not None:
                normalized[2]["source"] = "scaled_native_component"
                alternative, alt_faces, alt_info = improve_anisotropic_mesh(
                    rooms, cell, normalized, target_e, target_f, target_psi
                )
                alt_values = np.asarray(
                    compute_target_form_ratios(alternative, alt_faces)
                )
                alt_errors = np.abs(alt_values / target - 1)
                eligible = (
                    alt_errors.sum() < errors.sum() - 1e-08
                    and alt_errors.max() <= errors.max() + 1e-08
                )
                if target_psi is not None:
                    bv, ba = mesh_measure(best, faces)
                    av, aa = mesh_measure(alternative, alt_faces)
                    eligible &= (
                        abs(np.cbrt(36 * np.pi * av**2) / aa / target_psi - 1)
                        <= abs(np.cbrt(36 * np.pi * bv**2) / ba / target_psi - 1) + 0.01
                    )
                attempts += alt_info["affine_attempts"]
                if eligible:
                    best, faces, values, errors = (
                        alternative,
                        alt_faces,
                        alt_values,
                        alt_errors,
                    )
                    info.update(alt_info)
                    info["alternate_component_start"] = True
                    accepted += alt_info["affine_accepted_steps"]
    info.update(
        affine_attempts=attempts,
        affine_accepted_steps=accepted,
        form_before=initial.tolist(),
        form_after=values.tolist(),
        volume_mm3=mesh_measure(best, faces)[0],
    )
    if accepted:
        info["source"] = {
            "radial_free_cell": "radial_affine_free_cell",
            "native_free_cell": "native_affine_free_cell",
        }.get(info["source"], info["source"])
    return (best, faces, info)


def construct_native(rooms, cell, target, *, require_connected=True):
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Particle target volume must be finite and positive")
    free, origin = _free_cell(rooms, cell)
    components = sorted(free.decompose(), key=lambda p: p.volume(), reverse=True)
    largest = components[0].volume() if components else 0.0
    capacity = largest if require_connected else free.volume()
    if capacity < target * (1 - 1e-10):
        raise RuntimeError(
            f"Cell {cell}: connected capacity {largest:.12g} mm³, total free volume {free.volume():.12g} mm³, target {target:.12g} mm³; repair cell allocation"
        )
    source = components[0] if require_connected else free
    pts = np.asarray(source.to_mesh64().vert_properties)[:, :3]
    for normal in np.vstack([np.eye(3), -np.eye(3)]):
        proj = pts @ normal
        lo, hi = (float(proj.min()), float(proj.max()))
        candidate = source
        for _ in range(40):
            mid = (lo + hi) / 2.0
            candidate = source.trim_by_plane(normal, mid)
            volume = candidate.volume()
            if abs(volume / target - 1) < 1e-10:
                break
            if volume > target:
                lo = mid
            else:
                hi = mid
        if candidate.status().name != "NoError":
            raise RuntimeError(f"Free-cell volume cut failed: {candidate.status()}")
        ncomp = len(candidate.decompose())
        if require_connected and ncomp != 1:
            continue
        mesh = candidate.to_mesh64()
        vertices = np.asarray(mesh.vert_properties)[:, :3] + origin
        faces = np.asarray(mesh.tri_verts, np.int64)
        volume, _area = mesh_measure(vertices, faces)
        certified, residual = certify_mesh(rooms, cell, vertices, faces)
        if abs(volume / target - 1) > 1e-09 or not certified:
            raise RuntimeError(
                "Native fallback failed its volume/solid-containment check"
            )
        return (
            vertices,
            faces,
            {
                "source": "native_free_cell",
                "amplitude": 0.0,
                "free_volume_mm3": free.volume(),
                "largest_component_mm3": largest,
                "volume_mm3": volume,
                "components": ncomp,
                "residual_mm": residual,
            },
        )
    raise RuntimeError(
        f"Cell {cell}: no connected target-volume cut found; repair cell allocation"
    )


def construct_in_paste_cell(rooms, cell, target, paste_cells):
    candidates = np.asarray(paste_cells, np.int64)
    if candidates.size == 0:
        raise RuntimeError(f"Cell {cell}: no virtual-paste cell available")
    order = np.argsort(
        np.linalg.norm(
            rooms.centroid[candidates] - np.asarray(rooms.centroid[cell], float), axis=1
        ),
        kind="stable",
    )
    last: RuntimeError | None = None
    for donor in candidates[order]:
        try:
            vertices, faces, info = construct_native(rooms, int(donor), float(target))
        except RuntimeError as exc:
            last = exc
            continue
        return (
            vertices,
            faces,
            {
                **info,
                "source": "paste_cell_relocation",
                "donor_cell": int(donor),
                "original_cell": int(cell),
            },
        )
    raise RuntimeError(
        f"Cell {cell}: no virtual-paste cell can host a connected target-volume body ({last})"
    )


def construct_connected_transfer(rooms, cell, target, paste_cells):
    import manifold3d as m

    free, origin = _free_cell(rooms, cell)
    parts = free.decompose()
    if not parts:
        raise RuntimeError(f"Cell {cell}: no free component for a connected transfer")
    own = max(parts, key=lambda p: p.volume())
    vv, _, nn, dd = rooms.hull(cell)
    candidates = np.asarray(paste_cells, np.int64)
    candidates = candidates[
        np.argsort(
            np.linalg.norm(rooms.centroid[candidates] - origin, axis=1), kind="stable"
        )
    ]
    best = None
    for donor in candidates:
        pv = rooms.hull(int(donor))[0]
        distance = np.asarray(pv) @ np.asarray(nn).T - dd
        shared = (distance.min(axis=0) >= -1e-08) & (
            (np.abs(distance) < 1e-08).sum(axis=0) >= 3
        )
        if not shared.any():
            continue
        extra, extra_origin = _free_cell(rooms, int(donor))
        extra = extra.translate(extra_origin - origin)
        for j in np.flatnonzero(shared):
            normal = np.asarray(nn[j], float)
            offset = float(dd[j] - normal @ origin)
            lo, hi = (0.0, float(distance[:, j].max()))
            if (own + extra.trim_by_plane(-normal, -offset - hi)).volume() < target * (
                1 - 1e-10
            ):
                continue
            for _ in range(40):
                width = (lo + hi) / 2
                candidate = own + extra.trim_by_plane(-normal, -offset - width)
                volume = candidate.volume()
                if abs(volume / target - 1) < 1e-10:
                    break
                if volume > target:
                    hi = width
                else:
                    lo = width
            if candidate.status() != m.Error.NoError or len(candidate.decompose()) != 1:
                continue
            transferred = (candidate - free).volume()
            if best is None or transferred < best[0]:
                best = (transferred, candidate, int(donor), extra, float(width))
        if best is not None and best[0] <= target - own.volume() + target * 1e-09:
            break
    if best is None:
        raise RuntimeError(
            f"Cell {cell}: no adjacent virtual-paste slice provides a connected target-volume body"
        )
    transferred, candidate, donor, extra, width = best
    outside = candidate - (free + extra)
    if outside.status() != m.Error.NoError or outside.volume() > max(
        1e-12, target * 1e-10
    ):
        raise RuntimeError(
            "Connected transfer exceeds its certified construction territory"
        )
    mesh = candidate.to_mesh64()
    vertices = np.asarray(mesh.vert_properties)[:, :3] + origin
    faces = np.asarray(mesh.tri_verts, np.int64)
    volume, _area = mesh_measure(vertices, faces)
    if abs(volume / target - 1) > 1e-09:
        raise RuntimeError("Connected transfer failed its material-volume check")
    return (
        vertices,
        faces,
        {
            "source": "connected_cell_transfer",
            "amplitude": 0.0,
            "components": 1,
            "volume_mm3": volume,
            "free_volume_mm3": free.volume(),
            "largest_component_mm3": own.volume(),
            "donor_cell": donor,
            "transferred_volume_mm3": transferred,
            "slice_width_mm": width,
            "residual_mm": 0.0,
            "outside_allocated_territory_mm3": outside.volume(),
        },
    )


def pack_meshes(meshes):
    indices, vertices, faces, vp, fp = ([], [], [], [0], [0])
    for i, (v, f) in sorted(meshes.items()):
        indices.append(i)
        vertices.extend(np.asarray(v, float))
        faces.extend(np.asarray(f, np.int64))
        vp.append(len(vertices))
        fp.append(len(faces))
    return {
        "native_indices": np.asarray(indices, np.int64),
        "native_vertices": np.asarray(vertices, float).reshape(-1, 3),
        "native_faces": np.asarray(faces, np.int64).reshape(-1, 3),
        "native_vptr": np.asarray(vp, np.int64),
        "native_fptr": np.asarray(fp, np.int64),
    }


def unpack_meshes(z):
    if "native_indices" not in z:
        return {}
    verts = np.asarray(z["native_vertices"])
    faces = np.asarray(z["native_faces"])
    vptr = np.asarray(z["native_vptr"])
    fptr = np.asarray(z["native_fptr"])
    return {
        int(i): (verts[a:b], faces[c:d])
        for i, a, b, c, d in zip(
            z["native_indices"], vptr[:-1], vptr[1:], fptr[:-1], fptr[1:], strict=True
        )
    }
