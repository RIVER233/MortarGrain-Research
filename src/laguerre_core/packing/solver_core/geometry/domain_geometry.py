from __future__ import annotations
import numpy as np

DEFAULT_CYLINDER_N_SIDES = 64


def make_domain_spec(
    *,
    domain_type: str = "box",
    limits: np.ndarray,
    cylinder_center_xy: np.ndarray | None = None,
    cylinder_radius: float | None = None,
    cylinder_n_sides: int = DEFAULT_CYLINDER_N_SIDES,
) -> dict[str, object]:
    limits_arr = np.asarray(limits, dtype=float)
    domain_key = str(domain_type).strip().lower()
    if domain_key == "box":
        return {"type": "box", "limits": limits_arr.copy()}
    if domain_key != "cylinder":
        raise ValueError(f"Unsupported domain_type: {domain_type}")
    if cylinder_center_xy is None:
        center_xy = np.array(
            [
                0.5 * (limits_arr[0, 0] + limits_arr[0, 1]),
                0.5 * (limits_arr[1, 0] + limits_arr[1, 1]),
            ],
            dtype=float,
        )
    else:
        center_xy = np.asarray(cylinder_center_xy, dtype=float)
        if center_xy.shape != (2,):
            raise ValueError("cylinder_center_xy must be shape (2,)")
    if cylinder_radius is None:
        span_x = limits_arr[0, 1] - limits_arr[0, 0]
        span_y = limits_arr[1, 1] - limits_arr[1, 0]
        cylinder_radius = 0.5 * min(span_x, span_y)
    radius = float(cylinder_radius)
    if radius <= 0:
        raise ValueError("cylinder_radius must be positive")
    zmin = float(limits_arr[2, 0])
    zmax = float(limits_arr[2, 1])
    if zmax <= zmin:
        raise ValueError("Cylinder z range must be positive")
    bbox = np.array(
        [
            [center_xy[0] - radius, center_xy[0] + radius],
            [center_xy[1] - radius, center_xy[1] + radius],
            [zmin, zmax],
        ],
        dtype=float,
    )
    return {
        "type": "cylinder",
        "limits": bbox,
        "center_xy": center_xy,
        "radius": radius,
        "zmin": zmin,
        "zmax": zmax,
        "n_sides": max(int(cylinder_n_sides), 8),
    }


def domain_limits(domain_spec: dict[str, object]) -> np.ndarray:
    return np.asarray(domain_spec["limits"], dtype=float)


def shrink_domain(
    domain_spec: dict[str, object], margin_ratio: float
) -> dict[str, object]:
    ratio = max(float(margin_ratio), 0.0)
    domain_type = str(domain_spec["type"])
    limits_arr = domain_limits(domain_spec)
    if domain_type == "box":
        boundary_margin = (limits_arr[:, 1] - limits_arr[:, 0]) * ratio
        shrunk_limits = np.column_stack(
            [limits_arr[:, 0] + boundary_margin, limits_arr[:, 1] - boundary_margin]
        )
        return {"type": "box", "limits": shrunk_limits}
    if domain_type == "cylinder":
        radius = max(float(domain_spec["radius"]) * (1.0 - ratio), 1e-06)
        zmin = float(domain_spec["zmin"])
        zmax = float(domain_spec["zmax"])
        z_margin = (zmax - zmin) * ratio
        z_lo = zmin + z_margin
        z_hi = max(z_lo + 1e-06, zmax - z_margin)
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float)
        bbox = np.array(
            [
                [center_xy[0] - radius, center_xy[0] + radius],
                [center_xy[1] - radius, center_xy[1] + radius],
                [z_lo, z_hi],
            ],
            dtype=float,
        )
        return {
            "type": "cylinder",
            "limits": bbox,
            "center_xy": center_xy,
            "radius": radius,
            "zmin": z_lo,
            "zmax": z_hi,
            "n_sides": int(domain_spec.get("n_sides", DEFAULT_CYLINDER_N_SIDES)),
        }
    raise ValueError(f"Unsupported domain type: {domain_type}")


def sample_points_in_domain(
    domain_spec: dict[str, object], n_points: int, rng: np.random.Generator
) -> np.ndarray:
    n = max(int(n_points), 0)
    if n == 0:
        return np.empty((0, 3), dtype=float)
    domain_type = str(domain_spec["type"])
    if domain_type == "box":
        limits_arr = domain_limits(domain_spec)
        return rng.uniform(limits_arr[:, 0], limits_arr[:, 1], size=(n, 3))
    if domain_type == "cylinder":
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float)
        radius = float(domain_spec["radius"])
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        radial = radius * np.sqrt(rng.uniform(0.0, 1.0, size=n))
        x = center_xy[0] + radial * np.cos(theta)
        y = center_xy[1] + radial * np.sin(theta)
        z = rng.uniform(float(domain_spec["zmin"]), float(domain_spec["zmax"]), size=n)
        return np.column_stack([x, y, z])
    raise ValueError(f"Unsupported domain type: {domain_type}")


def project_point_to_domain(
    point: np.ndarray, domain_spec: dict[str, object], *, epsilon: float = 1e-06
) -> np.ndarray:
    p = np.asarray(point, dtype=float).copy()
    domain_type = str(domain_spec["type"])
    if domain_type == "box":
        limits_arr = domain_limits(domain_spec)
        p = np.clip(p, limits_arr[:, 0] + epsilon, limits_arr[:, 1] - epsilon)
        return p
    if domain_type == "cylinder":
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float)
        radius = max(float(domain_spec["radius"]) - epsilon, epsilon)
        zmin = float(domain_spec["zmin"]) + epsilon
        zmax = float(domain_spec["zmax"]) - epsilon
        p[2] = float(np.clip(p[2], zmin, zmax))
        dxy = p[:2] - center_xy
        dist = float(np.linalg.norm(dxy))
        if dist > radius:
            if dist <= 1e-12:
                dxy = np.array([radius, 0.0], dtype=float)
            else:
                dxy = dxy * (radius / dist)
            p[0] = center_xy[0] + dxy[0]
            p[1] = center_xy[1] + dxy[1]
        return p
    raise ValueError(f"Unsupported domain type: {domain_type}")


def point_in_domain(
    point: np.ndarray, domain_spec: dict[str, object], *, margin: float = 0.0
) -> bool:
    p = np.asarray(point, dtype=float)
    m = float(max(margin, 0.0))
    domain_type = str(domain_spec["type"])
    if domain_type == "box":
        limits_arr = domain_limits(domain_spec)
        return bool(
            np.all(p >= limits_arr[:, 0] + m) and np.all(p <= limits_arr[:, 1] - m)
        )
    if domain_type == "cylinder":
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float)
        radius = float(domain_spec["radius"]) - m
        if radius <= 0:
            return False
        radial_sq = float(np.sum((p[:2] - center_xy) ** 2))
        zmin = float(domain_spec["zmin"]) + m
        zmax = float(domain_spec["zmax"]) - m
        return bool(radial_sq <= radius * radius + 1e-09 and zmin <= p[2] <= zmax)
    raise ValueError(f"Unsupported domain type: {domain_type}")


def boundary_clearance(point: np.ndarray, domain_spec: dict[str, object]) -> float:
    p = np.asarray(point, dtype=float)
    domain_type = str(domain_spec["type"])
    if domain_type == "box":
        limits_arr = domain_limits(domain_spec)
        return float(np.min(np.minimum(p - limits_arr[:, 0], limits_arr[:, 1] - p)))
    if domain_type == "cylinder":
        center_xy = np.asarray(domain_spec["center_xy"], dtype=float)
        radial_dist = float(np.linalg.norm(p[:2] - center_xy))
        radial_clearance = float(domain_spec["radius"]) - radial_dist
        z_clearance = min(
            p[2] - float(domain_spec["zmin"]), float(domain_spec["zmax"]) - p[2]
        )
        return float(min(radial_clearance, z_clearance))
    raise ValueError(f"Unsupported domain type: {domain_type}")


def domain_volume(domain_spec: dict[str, object]) -> float:
    domain_type = str(domain_spec["type"])
    if domain_type == "box":
        limits_arr = domain_limits(domain_spec)
        return float(np.prod(limits_arr[:, 1] - limits_arr[:, 0]))
    if domain_type == "cylinder":
        return float(
            np.pi
            * float(domain_spec["radius"]) ** 2
            * (float(domain_spec["zmax"]) - float(domain_spec["zmin"]))
        )
    raise ValueError(f"Unsupported domain type: {domain_type}")


__all__ = [
    "DEFAULT_CYLINDER_N_SIDES",
    "boundary_clearance",
    "domain_limits",
    "domain_volume",
    "make_domain_spec",
    "point_in_domain",
    "project_point_to_domain",
    "sample_points_in_domain",
    "shrink_domain",
]
