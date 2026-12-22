from __future__ import annotations
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from laguerre_core.free_domain._carve import CarveResult, fan_vol_area

QHULL_CAPTURE_DIR = None
DEFAULT_TEXTURE_DEGREE_BAND: tuple[float, float] = (3.0, 10.0)


def robust_convex_hull(points):
    try:
        return ConvexHull(points)
    except QhullError:
        if QHULL_CAPTURE_DIR is not None:
            import hashlib
            from pathlib import Path

            points = np.asarray(points, float)
            directory = Path(QHULL_CAPTURE_DIR)
            directory.mkdir(exist_ok=True)
            digest = hashlib.sha256(points.tobytes()).hexdigest()
            np.savez(directory / f"hull_{digest}.npz", points=points)
        return ConvexHull(points, qhull_options="Qx")


class JointTextureFit:
    def __init__(self, tex, seed: int, q: float, *, fields=None):
        self.tex, self.q = (tex, float(q))
        c = (
            np.random.default_rng(int(seed))
            .normal(size=tex.basis.shape[1])
            .astype(tex.dtype)
        )
        self.degrees = np.unique(tex.degrees)
        self.fields = (
            np.asarray(fields, float)
            if fields is not None
            else np.column_stack(
                [
                    tex.basis[:, tex.degrees == ell].astype(float)
                    @ c[tex.degrees == ell].astype(float)
                    for ell in self.degrees
                ]
            )
        )
        if (
            self.fields.shape != (len(tex.dirs), len(self.degrees))
            or not np.isfinite(self.fields).all()
        ):
            raise ValueError("Degree fields do not match the texture grid")
        tri = tex.dirs[tex.faces]
        self.det = (
            np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
        )
        self.previous = None

    def groove(self, alpha: float):
        field = self.fields @ self.degrees.astype(float) ** (-alpha)
        g = np.maximum(-field, 0.0)
        return (g / max(float(g.max()), 1e-30)) ** self.q

    def fit_shape(
        self,
        reference_base,
        rot,
        volume,
        psi,
        elo,
        fla,
        mtd,
        amplitude,
        *,
        initial=None,
        initial_jacobian=None,
        record_jacobian=False,
        envelope=None,
        error_ceiling=None,
        axis_limit=None,
        error_penalty=4.0,
        max_nfev=16,
    ):
        from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

        tex = self.tex
        if envelope is not None:
            envelope = np.asarray(envelope, float)
            if (
                envelope.shape != (len(tex.dirs),)
                or not np.isfinite(envelope).all()
                or np.any(envelope <= 0)
            ):
                raise ValueError(
                    "Room envelope must contain a positive radius in every direction"
                )
            capacity = float(tex.vol_area(envelope[:, None])[0][0])
            if capacity < volume:
                raise ValueError(
                    "Room radial envelope cannot contain the target volume"
                )

        def close_volume(raw):
            if envelope is None:
                return raw

            def difference(scale):
                radii = np.minimum(envelope, scale * raw)
                return float(np.sum(self.det * radii[tex.faces].prod(axis=1))) - volume

            free_volume = float(np.sum(self.det * raw[tex.faces].prod(axis=1)))
            lower = (volume / free_volume) ** (1.0 / 3.0)
            upper = float(np.max(envelope / raw))
            lower = min(lower, upper)
            if difference(lower) >= -volume * 1e-12:
                return np.minimum(envelope, lower * raw)
            scale = brentq(difference, lower, upper, xtol=1e-12, rtol=1e-12)
            return np.minimum(envelope, scale * raw)

        local2 = (tex.dirs @ rot) ** 2
        cache = {}
        best = None
        targets = np.array([psi, elo, fla, max(mtd, 1e-05)])

        def evaluate(x, hull_faces=None):
            nonlocal best
            key = tuple(map(float, x))
            if hull_faces is None and key in cache:
                return cache[key][0]
            a, alpha, log_e, log_f = x[:4]
            if envelope is None:
                base = 1.0 / np.sqrt(
                    local2 @ np.array([np.exp(-2.0 * log_e), 1.0, np.exp(-2.0 * log_f)])
                )
            else:
                power = np.exp(x[4])
                axes = np.array([np.exp(log_e), 1.0, np.exp(log_f)])
                local = tex.dirs @ rot @ Rotation.from_rotvec(x[5:8]).as_matrix()
                base = np.sum((np.abs(local) / axes) ** power, axis=1) ** (-1.0 / power)
            g = self.groove(float(alpha))
            raw = close_volume(base * (1.0 - a * g))
            v, ar = tex.vol_area(raw[:, None])
            pts = raw[:, None] * tex.dirs
            measured_hull = hull_faces is None
            if measured_hull:
                hull = robust_convex_hull(pts)
                vh, ah = (hull.volume, hull.area)
                hull_faces = hull.simplices.copy()
                ht = pts[hull_faces]
                flip = (
                    np.einsum("ij,ij->i", ht[:, 0], np.cross(ht[:, 1], ht[:, 2])) < 0.0
                )
                hull_faces[flip] = hull_faces[flip][:, [0, 2, 1]]
            else:
                vh_arr, ah_arr = fan_vol_area(tex.dirs, hull_faces, raw[:, None])
                vh, ah = (float(vh_arr[0]), float(ah_arr[0]))
            req = (3.0 * v[0] / (4.0 * np.pi)) ** (1.0 / 3.0)
            got_mtd = max(0.0, vh - v[0]) / (ah * req)
            e, f = compute_target_form_ratios(pts, tex.faces)
            got_psi = (36.0 * np.pi * v[0] ** 2) ** (1.0 / 3.0) / ar[0]
            residual = (
                np.array([got_psi, e, f, got_mtd]) - np.array([psi, elo, fla, mtd])
            ) / targets
            actual_residual = residual.copy()
            if error_ceiling is not None:
                residual += (
                    error_penalty
                    * np.sign(residual)
                    * np.maximum(np.abs(residual) - error_ceiling, 0)
                )
            if measured_hull:
                cache[key] = (residual, hull_faces)
            score = float(residual @ residual)
            if measured_hull and (best is None or score < best[0]):
                s = (volume / v[0]) ** (1.0 / 3.0)
                best = (
                    score,
                    raw * s,
                    a,
                    alpha,
                    g,
                    s,
                    got_psi,
                    got_mtd,
                    np.array(x),
                    float(np.abs(actual_residual).max()),
                )
            return residual

        def stop_at_tolerance(x):
            if best[-1] <= 0.005:
                raise StopIteration

        axis_bound = np.log(
            max(elo * fla * 2.0, 3.0 if axis_limit is None else axis_limit)
        )
        lower = [0.0, 0.0, -axis_bound, -axis_bound]
        upper = [0.85, 6.0, axis_bound, axis_bound]
        x_scale = [0.2, 1.0, 0.3, 0.3]
        if envelope is not None:
            lower.append(np.log(1.2))
            upper.append(np.log(8.0))
            x_scale.append(0.5)
            lower.extend([-np.pi] * 3)
            upper.extend([np.pi] * 3)
            x_scale.extend([0.3] * 3)

        def jacobian(x):
            residual = evaluate(x)
            faces = cache[tuple(map(float, x))][1]
            jac = np.empty((4, len(x)))
            for j in range(len(x)):
                trial = np.array(x, float)
                step = 1e-05 * max(abs(float(x[j])), 1.0)
                if x[j] + step > upper[j]:
                    step = -step
                trial[j] += step
                jac[:, j] = (evaluate(trial, faces) - residual) / step
            return jac

        initial = np.array(
            [
                np.clip(amplitude, 0.001, 0.849),
                np.clip(tex.alpha, 0.0, 6.0),
                np.log(elo),
                -np.log(fla),
            ]
            if initial is None
            else initial,
            dtype=float,
        )
        if envelope is not None and len(initial) == 4:
            initial = np.r_[initial, np.log(2.0)]
        if envelope is not None and len(initial) == 5:
            initial = np.r_[initial, np.zeros(3)]
        initial = np.clip(initial, lower, upper)
        residual = evaluate(initial)
        if initial_jacobian is not None and best[-1] > 0.005:
            scales = np.array(x_scale)
            step = np.linalg.lstsq(
                np.asarray(initial_jacobian) * scales, -residual, rcond=0.001
            )[0]
            step *= scales / max(1.0, np.linalg.norm(step))
            evaluate(np.clip(initial + step, lower, upper))
            initial = best[-2].copy()
        for attempt in range(2):
            if best[-1] <= 0.005:
                break
            if attempt:
                if best[-1] <= 0.01:
                    break
                initial = best[-2].copy()
                initial[1] = 1.5
            least_squares(
                evaluate,
                initial,
                jac=jacobian,
                bounds=(lower, upper),
                x_scale=x_scale,
                max_nfev=max_nfev,
                ftol=0.0001,
                xtol=0.0001,
                gtol=0.0001,
                callback=stop_at_tolerance,
            )
        _, radii, a, alpha, g, s, got_psi, got_mtd, _, _ = best
        self.shape_parameters = best[-2].copy()
        self.shape_jacobian = (
            jacobian(self.shape_parameters) if record_jacobian else None
        )
        measured_volume, _ = tex.vol_area(radii[:, None])
        containment_base = reference_base if envelope is None else envelope
        fill = np.divide(
            radii,
            containment_base,
            out=np.zeros_like(radii),
            where=containment_base > 1e-30,
        ).max()
        return CarveResult(
            radii=radii[:, None],
            amplitude=np.array([a]),
            amplitude_max=np.array([0.85]),
            scale=np.array([s]),
            sphericity=np.array([got_psi]),
            volume=measured_volume,
            volume_error=measured_volume / volume - 1.0,
            fill=np.array([fill]),
            inside=np.array([fill <= 1.0 + 1e-09]),
            reached=np.array([abs(got_psi - psi) <= 0.001]),
            volume_limited=np.array([False]),
            groove=g[:, None],
            mtd_over_r=np.array([got_mtd]),
            spectral_alpha=np.array([alpha]),
        )

    def band_groove(
        self, alpha: float, band: tuple[float, float] | None = None
    ) -> np.ndarray:
        lo, hi = (
            DEFAULT_TEXTURE_DEGREE_BAND
            if band is None
            else (float(band[0]), float(band[1]))
        )
        deg = np.asarray(self.degrees, float)
        mask = (deg >= lo) & (deg <= hi)
        if not mask.any():
            raise ValueError(f"degree band {band} selects no basis degree")
        field = np.asarray(self.fields[:, mask], float) @ deg[mask] ** (-float(alpha))
        g = np.maximum(-field, 0.0)
        return (g / max(float(g.max()), 1e-30)) ** self.q

    def fit_on_base(
        self,
        base: np.ndarray,
        volume: float,
        psi: float,
        elo: float,
        fla: float,
        mtd: float,
        *,
        envelope: np.ndarray | None = None,
        rot: np.ndarray | None = None,
        amplitude: float = 0.18,
        max_nfev: int = 240,
        degree_band: tuple[float, float] | None = None,
        spectrum_penalty: dict | None = None,
        form_only: bool = False,
    ):
        from scipy.optimize import minimize
        from laguerre_core.geometry.morphology_metrics import compute_target_form_ratios

        tex = self.tex
        base = np.asarray(base, float)
        d = np.asarray(tex.dirs, float)
        if base.shape != (len(d),):
            raise ValueError("base must be a radial field on tex.dirs")
        if envelope is not None:
            envelope = np.asarray(envelope, float)
            if (
                envelope.shape != (len(d),)
                or not np.isfinite(envelope).all()
                or np.any(envelope <= 0)
            ):
                raise ValueError(
                    "Room envelope must contain a positive radius in every direction"
                )
            capacity = float(tex.vol_area(envelope[:, None])[0][0])
            if capacity < float(volume):
                raise ValueError(
                    "Room radial envelope cannot contain the target volume"
                )
        local = d if rot is None else d @ np.asarray(rot, float)
        target_vec = np.array([psi, elo, fla, max(mtd, 1e-05)], float)
        spec = None if spectrum_penalty is None else dict(spectrum_penalty)

        def spectrum_metrics(radii):
            c = np.linalg.lstsq(
                np.asarray(self.tex.basis, float),
                np.log(np.maximum(np.asarray(radii, float), 1e-12)),
                rcond=None,
            )[0]
            energy = c * c
            deg = np.asarray(self.tex.degrees, float)
            total = float(energy.sum()) + 1e-30
            low = float(energy[deg <= float(spec["low_order_l"])].sum() / total)
            centroid = float((deg * energy).sum() / total)
            return (low, centroid)

        def build(x):
            a, alpha, log_e, log_f = (
                float(x[0]),
                float(x[1]),
                float(x[2]),
                float(x[3]),
            )
            anis = np.linalg.norm(
                local * np.exp(np.array([log_e, 0.0, log_f]))[None, :], axis=1
            )
            g = (
                self.groove(alpha)
                if degree_band is None
                else self.band_groove(alpha, degree_band)
            )
            raw = base * anis * (1.0 - a * g)
            if envelope is None:
                radii = raw * (
                    float(volume) / max(float(tex.vol_area(raw[:, None])[0][0]), 1e-30)
                ) ** (1.0 / 3.0)
            else:

                def difference(s):
                    return float(
                        tex.vol_area(np.minimum(envelope, s * raw)[:, None])[0][0]
                    ) - float(volume)

                free_volume = float(tex.vol_area(raw[:, None])[0][0])
                lower = (float(volume) / max(free_volume, 1e-30)) ** (1.0 / 3.0)
                upper = float(np.max(envelope / np.maximum(raw, 1e-30)))
                lower = min(lower, upper)
                if difference(lower) >= -float(volume) * 1e-12:
                    radii = np.minimum(envelope, lower * raw)
                elif difference(upper) < 0.0:
                    return (None, None)
                else:
                    lo, hi = (float(lower), float(upper))
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        if difference(mid) < 0.0:
                            lo = mid
                        else:
                            hi = mid
                    radii = np.minimum(envelope, 0.5 * (lo + hi) * raw)
            return (radii, (a, alpha, log_e, log_f))

        best: dict = {}

        def residual(x):
            radii, params = build(x)
            if radii is None:
                return 1000000.0
            v, ar = tex.vol_area(radii[:, None])
            pts = radii[:, None] * d
            e, f = compute_target_form_ratios(pts, tex.faces)
            hull = robust_convex_hull(pts)
            req = (3.0 * float(v[0]) / (4.0 * np.pi)) ** (1.0 / 3.0)
            got_mtd = max(0.0, float(hull.volume) - float(v[0])) / max(
                float(hull.area) * req, 1e-30
            )
            got = np.array(
                [
                    (36.0 * np.pi * float(v[0]) ** 2) ** (1.0 / 3.0)
                    / max(float(ar[0]), 1e-30),
                    e,
                    f,
                    got_mtd,
                ]
            )
            res = (got - target_vec) / target_vec
            if form_only:
                res = res[[1, 2]]
            score = float(res @ res)
            low = centroid = float("nan")
            if spec is not None:
                low, centroid = spectrum_metrics(radii)
                pen = 0.0
                if "max_low_order_energy" in spec:
                    pen += max(0.0, low - float(spec["max_low_order_energy"]))
                if "min_centroid" in spec:
                    pen += max(
                        0.0,
                        (float(spec["min_centroid"]) - centroid)
                        / float(spec["min_centroid"]),
                    )
                score += float(spec.get("weight", 1.0)) * pen * pen
            if "score" not in best or score < best["score"]:
                best.update(
                    score=score,
                    radii=radii.copy(),
                    params=params,
                    measured=got.copy(),
                    residual_max=float(np.abs(res).max()),
                    volume_error=float(v[0]) / float(volume) - 1.0,
                    low_order_energy=low,
                    spectrum_centroid=centroid,
                )
            return float(res @ res)

        x0 = np.array([min(float(amplitude), 0.5), 1.0, 0.0, 0.0], float)
        minimize(
            residual,
            x0,
            method="Nelder-Mead",
            options={"maxfev": int(max_nfev), "xatol": 0.001, "fatol": 1e-08},
        )
        if "radii" not in best:
            raise ValueError("fit_on_base found no feasible form")
        return best

    def fit(self, base, volume: float, psi: float, mtd: float, amplitude: float):
        tex = self.tex
        base = np.asarray(base, float)
        btri = base[tex.faces]
        terms = self.det * btri.prod(axis=1)
        bvol = float(terms.sum())
        points = base[:, None] * tex.dirs
        p0, p1, p2 = points[tex.faces].transpose(1, 0, 2)
        e1, e2 = (p1 - p0, p2 - p0)
        cross0 = np.cross(e1, e2)
        cache = {}
        outcomes = {}
        best = None

        def prepare(alpha):
            if cache.get("alpha") == alpha:
                return
            g = self.groove(alpha)
            g0, g1, g2 = g[tex.faces].T
            coeff = np.array(
                [
                    bvol,
                    -np.sum(terms * (g0 + g1 + g2)),
                    np.sum(terms * (g0 * g1 + g1 * g2 + g2 * g0)),
                    -np.sum(terms * g0 * g1 * g2),
                ]
            )

            def vpoly(a):
                return float(np.polynomial.polynomial.polyval(a, coeff))

            amax = (
                0.0
                if bvol <= volume
                else 1.0
                if vpoly(1.0) >= volume
                else brentq(lambda a: vpoly(a) - volume, 0.0, 1.0)
            )
            d1, d2 = (
                p0 * g0[:, None] - p1 * g1[:, None],
                p0 * g0[:, None] - p2 * g2[:, None],
            )
            cache.update(
                alpha=alpha,
                groove=g,
                coeff=coeff,
                amax=amax,
                cross1=np.cross(d1, e2) + np.cross(e1, d2),
                cross2=np.cross(d1, d2),
            )

        def evaluate(x, hull_faces=None):
            nonlocal best
            key = tuple(map(float, x))
            if hull_faces is None and key in outcomes:
                return outcomes[key][0]
            fraction, alpha = map(float, x)
            prepare(alpha)
            a = fraction * cache["amax"]
            raw = base * (1.0 - a * cache["groove"])
            v = float(np.polynomial.polynomial.polyval(a, cache["coeff"]))
            cr = cross0 + a * cache["cross1"] + a * a * cache["cross2"]
            area = 0.5 * np.linalg.norm(cr, axis=1).sum()
            got_psi = (36.0 * np.pi * v * v) ** (1.0 / 3.0) / max(area, 1e-30)
            if hull_faces is None:
                hull = robust_convex_hull(raw[:, None] * tex.dirs)
                vh, ah = (hull.volume, hull.area)
                hull_faces = hull.simplices.copy()
                ht = (raw[:, None] * tex.dirs)[hull_faces]
                flip = (
                    np.einsum("ij,ij->i", ht[:, 0], np.cross(ht[:, 1], ht[:, 2])) < 0.0
                )
                hull_faces[flip] = hull_faces[flip][:, [0, 2, 1]]
                measured_hull = True
            else:
                vh_arr, ah_arr = fan_vol_area(tex.dirs, hull_faces, raw[:, None])
                vh, ah = (float(vh_arr[0]), float(ah_arr[0]))
                measured_hull = False
            req = (3.0 * max(v, 1e-30) / (4.0 * np.pi)) ** (1.0 / 3.0)
            got_mtd = max(0.0, vh - v) / max(ah * req, 1e-30)
            residual = np.array(
                [got_psi / psi - 1.0, (got_mtd - mtd) / max(mtd, 1e-05)]
            )
            score = float(residual @ residual)
            if measured_hull:
                outcomes[key] = (residual, hull_faces)
            if measured_hull and (best is None or score < best[0]):
                s = min((volume / max(v, 1e-30)) ** (1.0 / 3.0), 1.0)
                best = (
                    score,
                    raw * s,
                    a,
                    cache["amax"],
                    s,
                    got_psi,
                    cache["groove"].copy(),
                    got_mtd,
                    alpha,
                )
            return residual

        def jacobian(x):
            residual = evaluate(x)
            faces = outcomes[tuple(map(float, x))][1]
            jac = np.empty((2, 2))
            for j in range(2):
                trial = np.array(x, float)
                step = 1e-05 * max(abs(float(x[j])), 1.0)
                if x[j] + step > (1.0 if j == 0 else 6.0):
                    step = -step
                trial[j] += step
                jac[:, j] = (evaluate(trial, faces) - residual) / step
            return jac

        a_init, alpha_init = (
            self.previous if self.previous is not None else (amplitude, tex.alpha)
        )
        prepare(alpha_init)
        initial = [
            np.clip(a_init / max(cache["amax"], 1e-30), 0.001, 0.999),
            np.clip(alpha_init, 0.0, 6.0),
        ]
        evaluate(initial)
        evaluate([0.0, alpha_init])
        evaluate([1.0, alpha_init])
        if bvol > volume and best[0] > 2e-05:

            def stop_at_tolerance(x):
                if best[0] <= 2e-05:
                    raise StopIteration

            least_squares(
                evaluate,
                initial,
                jac=jacobian,
                bounds=([0.0, 0.0], [1.0, 6.0]),
                x_scale=[0.3, 1.0],
                max_nfev=16,
                ftol=0.0001,
                xtol=0.0001,
                gtol=0.0001,
                callback=stop_at_tolerance,
            )
        _, radii, a, amax, s, got_psi, g, got_mtd, alpha = best
        self.previous = (a, alpha)
        measured_volume, _ = tex.vol_area(radii[:, None])
        fill = np.divide(
            radii, base, out=np.zeros_like(radii), where=base > 1e-30
        ).max()
        return CarveResult(
            radii=radii[:, None],
            amplitude=np.array([a]),
            amplitude_max=np.array([amax]),
            scale=np.array([s]),
            sphericity=np.array([got_psi]),
            volume=measured_volume,
            volume_error=measured_volume / volume - 1.0,
            fill=np.array([fill]),
            inside=np.array([fill <= 1.0 + 1e-09]),
            reached=np.array([abs(got_psi - psi) <= 0.001]),
            volume_limited=np.array([bvol < volume]),
            groove=g[:, None],
            n_zero_base_dirs=np.array([np.count_nonzero(base <= 1e-30)]),
            mtd_over_r=np.array([got_mtd]),
            spectral_alpha=np.array([alpha]),
        )
