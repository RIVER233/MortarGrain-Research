from __future__ import annotations
import numpy as np

EPS = 1e-15
MORPH_METRIC_KEYS = ("sphericity", "elongation", "flatness")
DEFAULT_METRIC_WEIGHTS = {"sphericity": 0.4, "elongation": 1.0, "flatness": 1.0}


def compute_sphericity(volume: float, surface_area: float) -> float:
    if volume <= 1e-15 or surface_area <= EPS:
        return 1.0
    equiv_r = (3.0 * volume / (4.0 * np.pi)) ** (1.0 / 3.0)
    return float(4.0 * np.pi * equiv_r**2 / (surface_area + EPS))


def compute_surface_covariance(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    verts = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces, dtype=np.int64)
    if len(verts) < 3 or len(tri) < 1:
        return np.eye(3)
    p = verts[tri]
    area = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    w = float(area.sum())
    if w <= EPS:
        return np.eye(3)
    s = p.sum(axis=1)
    mom = (
        np.einsum("f,fic,fid->cd", area, p, p) + np.einsum("f,fc,fd->cd", area, s, s)
    ) / 12.0
    centroid = np.einsum("f,fc->c", area, s) / (3.0 * w)
    return mom / w - np.outer(centroid, centroid)


def compute_surface_pca_axis_lengths(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    cov = compute_surface_covariance(vertices, faces)
    lam = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
    return 2.0 * np.sqrt(lam)


def compute_surface_pca_axis_ratios(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[float, float]:
    lengths = compute_surface_pca_axis_lengths(vertices, faces)
    if lengths[0] <= EPS:
        return (1.0, 1.0)
    return (
        float(lengths[0] / max(lengths[1], EPS)),
        float(lengths[1] / max(lengths[2], EPS)),
    )


def compute_target_form_ratios(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[float, float]:
    verts = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces, dtype=np.int64)
    if len(verts) < 3 or len(tri) < 1:
        return (1.0, 1.0)
    axes = np.linalg.eigh(compute_surface_covariance(verts, tri))[1][:, ::-1]
    d = np.sort(np.ptp(verts @ axes, axis=0))[::-1]
    if d[1] <= EPS or d[2] <= EPS:
        return (1.0, 1.0)
    return (float(d[0] / d[1]), float(d[1] / d[2]))


def compute_pca_axis_lengths(vertices: np.ndarray) -> np.ndarray:
    verts = np.asarray(vertices, dtype=float)
    if verts.shape[0] <= 1:
        return np.zeros(3, dtype=float)
    center = np.mean(verts, axis=0)
    centered = verts - center
    n = int(verts.shape[0])
    cov = np.asarray(centered.T @ centered / float(max(n - 1, 1)), dtype=float)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
    return np.asarray(2.0 * np.sqrt(eigvals + EPS), dtype=float)


def compute_pca_axis_ratios(vertices: np.ndarray) -> tuple[float, float]:
    lengths = compute_pca_axis_lengths(vertices)
    if lengths[0] <= EPS:
        return (1.0, 1.0)
    elongation = float(lengths[0] / (lengths[1] + EPS))
    flatness = float(lengths[1] / (lengths[2] + EPS))
    return (elongation, flatness)


def compute_morphology_metrics(
    vertices: np.ndarray, volume: float, surface_area: float, *, clip: bool = False
) -> dict[str, float]:
    sphericity = compute_sphericity(volume, surface_area)
    elongation, flatness = compute_pca_axis_ratios(vertices)
    if clip:
        sphericity = float(np.clip(sphericity, 0.0, 1.0))
        elongation = float(np.clip(elongation, 1.0, 10.0))
        flatness = float(np.clip(flatness, 1.0, 10.0))
    return {"sphericity": sphericity, "elongation": elongation, "flatness": flatness}


def compute_angularity_index(mesh) -> float:
    try:
        import trimesh as _tm

        if not isinstance(mesh, _tm.Trimesh):
            return float("nan")
    except ImportError:
        return float("nan")
    try:
        if mesh.is_empty:
            return float("nan")
        face_pairs = mesh.face_adjacency
        if face_pairs is None or len(face_pairs) == 0:
            return float("nan")
        edge_verts = mesh.face_adjacency_edges
        if edge_verts is None or len(edge_verts) == 0:
            return float("nan")
        v0 = mesh.vertices[edge_verts[:, 0]]
        v1 = mesh.vertices[edge_verts[:, 1]]
        edge_lengths = np.linalg.norm(v1 - v0, axis=1)
        if not np.any(edge_lengths > 0):
            return float("nan")
        n0 = mesh.face_normals[face_pairs[:, 0]]
        n1 = mesh.face_normals[face_pairs[:, 1]]
        cos_theta = np.clip(np.sum(n0 * n1, axis=1), -1.0, 1.0)
        theta = np.arccos(cos_theta)
        return float(np.sqrt(np.average(theta**2, weights=edge_lengths)) / np.pi)
    except (IndexError, ValueError, AttributeError):
        return float("nan")


def compute_gaussian_curvature_metrics(
    vertices: np.ndarray, faces: np.ndarray, volume: float | None = None
) -> dict[str, float]:
    p = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or f.ndim != 2
        or (f.shape[1] != 3)
        or (len(f) == 0)
    ):
        return {
            k: float("nan")
            for k in (
                "gaussian_curvature_r2_mean",
                "gaussian_curvature_r2_mean_abs",
                "gaussian_curvature_r2_p95_abs",
                "gaussian_curvature_r2_max_abs",
                "gaussian_curvature_integral_abs_4pi",
                "gaussian_curvature_integral_signed_4pi",
            )
        }
    tri = p[f]
    e01 = tri[:, 1] - tri[:, 0]
    e02 = tri[:, 2] - tri[:, 0]
    e10 = tri[:, 0] - tri[:, 1]
    e12 = tri[:, 2] - tri[:, 1]
    e20 = tri[:, 0] - tri[:, 2]
    e21 = tri[:, 1] - tri[:, 2]

    def angle(a, b):
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        return np.arccos(
            np.clip(np.einsum("ij,ij->i", a, b) / np.maximum(na * nb, EPS), -1.0, 1.0)
        )

    angles = np.column_stack((angle(e01, e02), angle(e10, e12), angle(e20, e21)))
    area = 0.5 * np.linalg.norm(np.cross(e01, e02), axis=1)
    angle_sum = np.zeros(len(p), float)
    area_sum = np.zeros(len(p), float)
    for j in range(3):
        np.add.at(angle_sum, f[:, j], angles[:, j])
        np.add.at(area_sum, f[:, j], area / 3.0)
    ok = area_sum > EPS
    deficit = 2.0 * np.pi - angle_sum
    k = np.full(len(p), np.nan)
    k[ok] = deficit[ok] / area_sum[ok]
    if volume is None or not np.isfinite(volume) or volume <= 0.0:
        vv = (
            np.abs(
                np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
            ).sum()
            / 6.0
        )
    else:
        vv = float(volume)
    r_eq = (3.0 * vv / (4.0 * np.pi)) ** (1.0 / 3.0) if vv > EPS else np.nan
    kr2 = k * r_eq * r_eq
    w = area_sum[ok]
    x = kr2[ok]
    if not len(x) or not np.isfinite(r_eq):
        return {
            name: float("nan")
            for name in (
                "gaussian_curvature_r2_mean",
                "gaussian_curvature_r2_mean_abs",
                "gaussian_curvature_r2_p95_abs",
                "gaussian_curvature_r2_max_abs",
                "gaussian_curvature_integral_abs_4pi",
                "gaussian_curvature_integral_signed_4pi",
            )
        }
    return {
        "gaussian_curvature_r2_mean": float(np.average(x, weights=w)),
        "gaussian_curvature_r2_mean_abs": float(np.average(np.abs(x), weights=w)),
        "gaussian_curvature_r2_p95_abs": float(np.quantile(np.abs(x), 0.95)),
        "gaussian_curvature_r2_max_abs": float(np.max(np.abs(x))),
        "gaussian_curvature_integral_abs_4pi": float(
            np.sum(np.abs(k[ok]) * w) / (4.0 * np.pi)
        ),
        "gaussian_curvature_integral_signed_4pi": float(
            np.sum(k[ok] * w) / (4.0 * np.pi)
        ),
    }


def compute_mean_curvature_metrics(
    vertices: np.ndarray, faces: np.ndarray, volume: float | None = None
) -> dict[str, float]:
    p = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64)
    names = (
        "mean_curvature_integral_4pi_r",
        "mean_curvature_edge_r_over_l_mean",
        "mean_curvature_edge_r_over_l_p95",
        "mean_curvature_edge_r_over_l_max",
    )
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or f.ndim != 2
        or (f.shape[1] != 3)
        or (len(f) == 0)
    ):
        return {k: float("nan") for k in names}
    tri = p[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fnorm = np.linalg.norm(cross, axis=1)
    okf = fnorm > EPS
    normals = np.zeros_like(cross)
    normals[okf] = cross[okf] / fnorm[okf, None]
    fc = tri.mean(axis=1)
    inward = np.einsum("ij,ij->i", normals, fc) < 0.0
    normals[inward] *= -1.0
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for i, face in enumerate(f):
        for a, b in (
            (int(face[0]), int(face[1])),
            (int(face[1]), int(face[2])),
            (int(face[2]), int(face[0])),
        ):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(i)
    lengths = []
    angles = []
    for (a, b), fs in edge_faces.items():
        if len(fs) != 2:
            continue
        ell = float(np.linalg.norm(p[a] - p[b]))
        if ell <= EPS:
            continue
        theta = float(
            np.arccos(np.clip(np.dot(normals[fs[0]], normals[fs[1]]), -1.0, 1.0))
        )
        lengths.append(ell)
        angles.append(theta)
    if not lengths:
        return {k: float("nan") for k in names}
    lengths = np.asarray(lengths)
    angles = np.asarray(angles)
    if volume is None or not np.isfinite(volume) or volume <= 0.0:
        vv = (
            np.abs(
                np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))
            ).sum()
            / 6.0
        )
    else:
        vv = float(volume)
    r_eq = (3.0 * vv / (4.0 * np.pi)) ** (1.0 / 3.0) if vv > EPS else np.nan
    q = angles * r_eq / np.maximum(lengths, EPS)
    integrated = 0.5 * float(np.sum(lengths * angles))
    return {
        "mean_curvature_integral_4pi_r": float(integrated / (4.0 * np.pi * r_eq)),
        "mean_curvature_edge_r_over_l_mean": float(np.average(q, weights=lengths)),
        "mean_curvature_edge_r_over_l_p95": float(np.quantile(q, 0.95)),
        "mean_curvature_edge_r_over_l_max": float(np.max(q)),
    }
