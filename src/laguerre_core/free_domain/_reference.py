from __future__ import annotations
import numpy as np

__all__ = [
    "poly_area",
    "poly_disk_area",
    "cell_volume_in_ball",
    "face_area_in_ball",
    "to_ball_frame",
    "polytope_halfspaces",
    "polytope_cell_volume",
    "face_covered_by_halfspaces",
    "polytope_face_covered_area",
]
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)


def poly_area(poly: np.ndarray) -> float:
    p = np.asarray(poly, dtype=float)
    if len(p) < 3:
        return 0.0
    x, y = (p[:, 0], p[:, 1])
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _inside_origin_convex(p: np.ndarray, tol: float) -> bool:
    cr = p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)
    return bool(np.all(cr >= -tol))


def poly_disk_area(
    poly: np.ndarray, center, radius: float, tol: float = 1e-12
) -> float:
    p = np.asarray(poly, dtype=float) - np.asarray(center, dtype=float)
    if len(p) < 3 or radius <= 0.0:
        return 0.0
    if poly_area(p) < 0.0:
        p = p[::-1].copy()
    r2 = radius * radius
    d2 = (p * p).sum(1)
    inside = d2 <= r2 * (1.0 + 1e-12)
    if inside.all():
        return poly_area(p)
    n = len(p)
    seg: list[tuple[np.ndarray, np.ndarray] | None] = []
    for i in range(n):
        a, b = (p[i], p[(i + 1) % n])
        d = b - a
        aa = float(d @ d)
        if aa <= 1e-300:
            seg.append(None)
            continue
        bb = 2.0 * float(a @ d)
        cc = float(a @ a) - r2
        disc = bb * bb - 4.0 * aa * cc
        if disc < 0.0:
            seg.append(None)
            continue
        sq = np.sqrt(max(disc, 0.0))
        t0 = (-bb - sq) / (2.0 * aa)
        t1 = (-bb + sq) / (2.0 * aa)
        lo, hi = (max(0.0, min(t0, t1)), min(1.0, max(t0, t1)))
        if hi - lo <= 1e-14:
            seg.append(None)
            continue
        seg.append((a + lo * d, a + hi * d))
    if not any((s is not None for s in seg)):
        return float(np.pi * r2) if _inside_origin_convex(p, tol) else 0.0
    chains: list[list[np.ndarray]] = []
    for s in seg:
        if s is None:
            continue
        if chains and float(np.linalg.norm(chains[-1][-1] - s[0])) <= 1e-09 * radius:
            chains[-1].append(s[1])
        else:
            chains.append([s[0], s[1]])
    if (
        len(chains) > 1
        and float(np.linalg.norm(chains[-1][-1] - chains[0][0])) <= 1e-09 * radius
    ):
        chains[0] = chains.pop() + chains[0]
    area = 0.0
    for k, ch in enumerate(chains):
        for a, b in zip(ch[:-1], ch[1:], strict=True):
            area += 0.5 * float(a[0] * b[1] - a[1] * b[0])
        nxt = chains[(k + 1) % len(chains)][0]
        dtheta = (np.arctan2(nxt[1], nxt[0]) - np.arctan2(ch[-1][1], ch[-1][0])) % (
            2.0 * np.pi
        )
        if len(chains) == 1 and dtheta < 1e-14:
            dtheta = 2.0 * np.pi
        area += 0.5 * r2 * dtheta
    return float(area)


def _clip_poly_halfplanes(
    poly: np.ndarray, normals: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    for nrm, b in zip(normals, rhs, strict=True):
        if len(poly) < 3:
            return poly[:0]
        s = poly @ nrm - b
        if np.all(s <= 1e-15):
            continue
        if np.all(s >= -1e-15):
            return poly[:0]
        keep = []
        m = len(poly)
        for i in range(m):
            j = (i + 1) % m
            si, sj = (s[i], s[j])
            if si <= 0.0:
                keep.append(poly[i])
            if (si > 0.0) != (sj > 0.0):
                t = si / (si - sj)
                keep.append(poly[i] + t * (poly[j] - poly[i]))
        poly = np.asarray(keep, dtype=float) if keep else poly[:0]
    return poly


def _cross_section(n2d: np.ndarray, c2d: np.ndarray, r: float) -> np.ndarray:
    big = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0]])
    return _clip_poly_halfplanes(big, n2d, c2d)


def to_ball_frame(
    points: np.ndarray, center: np.ndarray, rot: np.ndarray, semi: np.ndarray
) -> np.ndarray:
    p = np.asarray(points, dtype=float) - np.asarray(center, dtype=float)
    return p @ np.asarray(rot, dtype=float) / np.asarray(semi, dtype=float)


def cell_volume_in_ball(
    cell_verts: np.ndarray,
    cell_faces: list[list[int]],
    face_normals: np.ndarray,
    face_rhs: np.ndarray,
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    cell_volume: float | None = None,
) -> float:
    verts = np.asarray(cell_verts, dtype=float)
    if len(verts) < 4:
        return 0.0
    y = to_ball_frame(verts, center, rot, semi)
    q = (y * y).sum(1)
    if np.all(q <= 1.0 + 1e-12):
        if cell_volume is None:
            cell_volume = _cell_volume_from_faces(verts, cell_faces)
        return float(cell_volume)
    m = (np.asarray(rot).T @ np.asarray(face_normals, dtype=float).T).T * semi
    d = (
        np.asarray(face_rhs, dtype=float)
        - np.asarray(face_normals, dtype=float) @ center
    )
    z_lo = max(-1.0, float(y[:, 2].min()))
    z_hi = min(1.0, float(y[:, 2].max()))
    if z_hi - z_lo <= 1e-12:
        return 0.0
    zs = [z_lo, z_hi]
    zs.extend(y[:, 2].tolist())
    seen: set[tuple[int, int]] = set()
    for face in cell_faces:
        k = len(face)
        for i in range(k):
            a_i, b_i = (int(face[i]), int(face[(i + 1) % k]))
            key = (min(a_i, b_i), max(a_i, b_i))
            if key in seen:
                continue
            seen.add(key)
            a, b = (y[a_i], y[b_i])
            dv = b - a
            A = float(dv @ dv)
            if A <= 1e-300:
                continue
            B = 2.0 * float(a @ dv)
            C = float(a @ a) - 1.0
            disc = B * B - 4.0 * A * C
            if disc <= 0.0:
                continue
            sq = np.sqrt(disc)
            for t in ((-B - sq) / (2.0 * A), (-B + sq) / (2.0 * A)):
                if 0.0 <= t <= 1.0:
                    zs.append(float((a + t * dv)[2]))
    zs = np.asarray(sorted(set(zs)))
    zs = zs[(zs >= z_lo - 1e-15) & (zs <= z_hi + 1e-15)]
    zs = np.unique(np.clip(zs, z_lo, z_hi))
    if len(zs) < 2:
        return 0.0
    return float(_integrate(zs, m[:, :2], m[:, 2], d) * np.prod(semi))


def _integrate(zs, m_xy, m_z, d) -> float:
    total = 0.0
    for a, b in zip(zs[:-1], zs[1:], strict=True):
        if b - a <= 1e-14:
            continue
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        acc = 0.0
        for xi, wi in zip(_GL_X, _GL_W, strict=True):
            z = mid + half * xi
            r = np.sqrt(max(0.0, 1.0 - z * z))
            if r <= 1e-15:
                continue
            poly = _cross_section(m_xy, d - m_z * z, r)
            if len(poly) >= 3:
                acc += wi * poly_disk_area(poly, (0.0, 0.0), r)
        total += half * acc
    return total


def _cell_volume_from_faces(verts: np.ndarray, faces: list[list[int]]) -> float:
    ref = verts.mean(0)
    vol = 0.0
    for face in faces:
        a = verts[face[0]]
        for k in range(1, len(face) - 1):
            b, c = (verts[face[k]], verts[face[k + 1]])
            vol += float(np.dot(a - ref, np.cross(b - ref, c - ref))) / 6.0
    return abs(vol)


def face_area_in_ball(
    face_verts: np.ndarray,
    normal: np.ndarray,
    rhs: float,
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
) -> float:
    fv = np.asarray(face_verts, dtype=float)
    if len(fv) < 3:
        return 0.0
    y = to_ball_frame(fv, center, rot, semi)
    m = np.asarray(rot).T @ np.asarray(normal, dtype=float) * semi
    d = float(rhs) - float(np.asarray(normal, dtype=float) @ center)
    nn = float(m @ m)
    if nn <= 1e-300:
        return 0.0
    h = d / np.sqrt(nn)
    if abs(h) >= 1.0:
        return 0.0
    r = np.sqrt(max(0.0, 1.0 - h * h))
    foot = d / nn * m
    u = np.cross(m, [0.0, 0.0, 1.0])
    if float(u @ u) < 1e-12:
        u = np.cross(m, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(m / np.linalg.norm(m), u)
    rel = y - foot
    poly = np.stack([rel @ u, rel @ v], axis=1)
    jac = np.linalg.norm(m) / (np.linalg.norm(normal) * float(np.prod(semi)))
    return poly_disk_area(poly, (0.0, 0.0), r) / jac


def _ellipse_section_2d(
    normal: np.ndarray,
    rhs: float,
    center: np.ndarray,
    rot: np.ndarray,
    semi: np.ndarray,
    origin: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
):
    q = rot @ np.diag(1.0 / (semi * semi)) @ rot.T
    d = np.asarray(origin, dtype=float) - np.asarray(center, dtype=float)
    a2 = np.array([[u @ q @ u, u @ q @ v], [v @ q @ u, v @ q @ v]])
    g = np.array([u @ q @ d, v @ q @ d])
    h = float(d @ q @ d)
    try:
        inv = np.linalg.inv(a2)
    except np.linalg.LinAlgError:
        return None
    ce = -inv @ g
    r2 = 1.0 - h + float(g @ inv @ g)
    if r2 <= 0.0:
        return None
    return (ce, a2, r2, inv)


def _interval_union_length(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    lo, hi = intervals[0]
    for a, b in intervals[1:]:
        if a > hi:
            total += hi - lo
            lo, hi = (a, b)
        else:
            hi = max(hi, b)
    return total + (hi - lo)


def _polygon_interval(poly: np.ndarray, y: float) -> tuple[float, float] | None:
    xs = []
    n = len(poly)
    for i in range(n):
        a, b = (poly[i], poly[(i + 1) % n])
        if (a[1] - y) * (b[1] - y) <= 0.0 and abs(a[1] - b[1]) > 1e-300:
            t = (y - a[1]) / (b[1] - a[1])
            xs.append(a[0] + t * (b[0] - a[0]))
        elif abs(a[1] - y) <= 1e-15:
            xs.append(a[0])
    if len(xs) < 2:
        return None
    return (min(xs), max(xs))


def _ellipse_interval(section, y: float) -> tuple[float, float] | None:
    ce, a2, r2, inv = section
    dy = y - ce[1]
    a11, a12, a22 = (a2[0, 0], a2[0, 1], a2[1, 1])
    c = a22 * dy * dy - r2
    disc = (a12 * dy) ** 2 - a11 * c
    if disc <= 0.0 or a11 <= 1e-300:
        return None
    sq = np.sqrt(disc)
    xc = ce[0] - a12 * dy / a11
    return (xc - sq / a11, xc + sq / a11)


def face_area_free_world(
    face_verts: np.ndarray,
    normal: np.ndarray,
    rhs: float,
    bodies: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    tol: float = 1e-09,
    max_depth: int = 22,
) -> float:
    fv = np.asarray(face_verts, dtype=float)
    if len(fv) < 3 or not bodies:
        return 0.0
    nhat = np.asarray(normal, dtype=float)
    nhat = nhat / np.linalg.norm(nhat)
    origin = fv.mean(axis=0)
    u = np.cross(nhat, [0.0, 0.0, 1.0])
    if float(u @ u) < 1e-24:
        u = np.cross(nhat, [1.0, 0.0, 0.0])
    u = u / np.linalg.norm(u)
    v = np.cross(nhat, u)
    poly = np.stack([(fv - origin) @ u, (fv - origin) @ v], axis=1)
    if poly_area(poly) < 0.0:
        poly = poly[::-1]
    sections = []
    for c, r, s in bodies:
        sec = _ellipse_section_2d(nhat, rhs, c, r, s, origin, u, v)
        if sec is not None:
            sections.append(sec)
    if not sections:
        return float(abs(poly_area(poly)))

    def free_length(y: float) -> float:
        iv = _polygon_interval(poly, y)
        if iv is None:
            return 0.0
        lo, hi = iv
        covered = []
        for sec in sections:
            e = _ellipse_interval(sec, y)
            if e is None:
                continue
            a, b = (max(e[0], lo), min(e[1], hi))
            if b > a:
                covered.append((a, b))
        return hi - lo - _interval_union_length(covered)

    y0, y1 = (float(poly[:, 1].min()), float(poly[:, 1].max()))
    if y1 - y0 <= 1e-15:
        return 0.0

    def simpson(a: float, b: float, fa: float, fm: float, fb: float) -> float:
        return (b - a) / 6.0 * (fa + 4.0 * fm + fb)

    def adaptive(
        a: float,
        b: float,
        fa: float,
        fm: float,
        fb: float,
        whole: float,
        eps: float,
        depth: int,
    ) -> float:
        m = 0.5 * (a + b)
        lm = 0.5 * (a + m)
        rm = 0.5 * (m + b)
        flm, frm = (free_length(lm), free_length(rm))
        left = simpson(a, m, fa, flm, fm)
        right = simpson(m, b, fm, frm, fb)
        if depth >= max_depth or abs(left + right - whole) <= 15.0 * eps:
            return left + right + (left + right - whole) / 15.0
        return adaptive(a, m, fa, flm, fm, left, eps * 0.5, depth + 1) + adaptive(
            m, b, fm, frm, fb, right, eps * 0.5, depth + 1
        )

    n_panel = 48
    eps = max(tol, 1e-12)
    total = 0.0
    for k in range(n_panel):
        a = y0 + (y1 - y0) * k / n_panel
        b = y0 + (y1 - y0) * (k + 1) / n_panel
        fa, fm, fb = (free_length(a), free_length(0.5 * (a + b)), free_length(b))
        total += adaptive(a, b, fa, fm, fb, simpson(a, b, fa, fm, fb), eps / n_panel, 0)
    return float(total)


def polytope_halfspaces(
    verts: np.ndarray, faces: np.ndarray, tol: float = 1e-09
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n = n / ln[:, None]
    d = np.einsum("ij,ij->i", n, t[:, 0])
    ref = v.mean(axis=0)
    flip = n @ ref - d > 0.0
    n[flip] *= -1.0
    d[flip] *= -1.0
    keep: list[int] = []
    for k in range(len(n)):
        if not any(
            (
                n[j] @ n[k] > 1.0 - tol
                and abs(d[j] - d[k]) <= tol * max(1.0, abs(d[k]))
                for j in keep
            )
        ):
            keep.append(k)
    return (n[keep], d[keep])


def _mesh_edges(faces) -> list[tuple[int, int]]:
    seen = set()
    for face in faces:
        k = len(face)
        for i in range(k):
            a, b = (int(face[i]), int(face[(i + 1) % k]))
            seen.add((min(a, b), max(a, b)))
    return sorted(seen)


def polytope_cell_volume(
    cell_verts: np.ndarray,
    cell_faces: list[list[int]],
    face_normals: np.ndarray,
    face_rhs: np.ndarray,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    tol: float = 1e-09,
) -> float:
    from scipy.spatial import ConvexHull

    cv = np.asarray(cell_verts, dtype=float)
    cn = np.asarray(face_normals, dtype=float)
    cr = np.asarray(face_rhs, dtype=float)
    bv = np.asarray(body_verts, dtype=float)
    bf = np.asarray(body_faces, dtype=np.int64)
    if len(cv) < 4:
        return 0.0
    pn, pd = polytope_halfspaces(bv, bf)
    scale = max(float(np.ptp(bv, axis=0).max()), 1e-09)
    atol = tol * scale
    pts: list[np.ndarray] = []
    sc = cv @ pn.T - pd
    if (sc <= atol).all(axis=1).any():
        pts.append(cv[(sc <= atol).all(axis=1)])
    sb = bv @ cn.T - cr
    if (sb <= atol).all(axis=1).any():
        pts.append(bv[(sb <= atol).all(axis=1)])

    def crossings(
        a_verts: np.ndarray,
        a_planes_n: np.ndarray,
        a_planes_d: np.ndarray,
        b_planes_n: np.ndarray,
        b_planes_d: np.ndarray,
        edges: list[tuple[int, int]],
    ) -> list[np.ndarray]:
        out = []
        for i, j in edges:
            A, B = (a_verts[i], a_verts[j])
            for k in range(len(b_planes_n)):
                sa = b_planes_n[k] @ A - b_planes_d[k]
                sbb = b_planes_n[k] @ B - b_planes_d[k]
                if (sa > 0.0) == (sbb > 0.0):
                    continue
                t = sa / (sa - sbb)
                q = A + t * (B - A)
                if (q @ b_planes_n.T - b_planes_d <= atol).all() and (
                    q @ a_planes_n.T - a_planes_d <= atol
                ).all():
                    out.append(q[None, :])
        return out

    cell_edges = _mesh_edges(cell_faces)
    pts += crossings(cv, cn, cr, pn, pd, cell_edges)
    pts += crossings(bv, pn, pd, cn, cr, _mesh_edges(bf))
    if not pts:
        return 0.0
    P = np.vstack(pts)
    if len(P) < 4:
        return 0.0
    try:
        return float(ConvexHull(P).volume)
    except Exception:
        return 0.0


def face_covered_by_halfspaces(
    face_verts: np.ndarray, pn: np.ndarray, pd: np.ndarray
) -> float:
    fv = np.asarray(face_verts, dtype=float)
    if len(fv) < 3:
        return 0.0
    poly = fv
    for n, d in zip(pn, pd, strict=True):
        if len(poly) < 3:
            return 0.0
        s = poly @ n - d
        if np.all(s <= 0.0):
            continue
        if np.all(s > 0.0):
            return 0.0
        keep = []
        m = len(poly)
        for i in range(m):
            j = (i + 1) % m
            si, sj = (s[i], s[j])
            if si <= 0.0:
                keep.append(poly[i])
            if (si > 0.0) != (sj > 0.0):
                t = si / (si - sj)
                keep.append(poly[i] + t * (poly[j] - poly[i]))
        poly = np.asarray(keep, dtype=float)
    if len(poly) < 3:
        return 0.0
    nrm = np.cross(poly[1] - poly[0], poly[2] - poly[0])
    ln = np.linalg.norm(nrm)
    if ln <= 1e-300:
        return 0.0
    return float(
        0.5 * abs(np.cross(poly, np.roll(poly, -1, axis=0)).sum(axis=0) @ (nrm / ln))
    )


def polytope_face_covered_area(
    face_verts: np.ndarray, body_verts: np.ndarray, body_faces: np.ndarray
) -> float:
    pn, pd = polytope_halfspaces(body_verts, body_faces)
    return face_covered_by_halfspaces(face_verts, pn, pd)
