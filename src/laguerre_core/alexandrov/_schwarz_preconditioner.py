from __future__ import annotations
import numpy as np


class SchwarzPreconditioner:
    def __init__(
        self,
        system: object,
        clusters: list[np.ndarray],
        active_indices: np.ndarray,
        damping: float = 1e-06,
        n_jobs: int = 1,
    ):
        from scipy.linalg import lu_factor as _lu_factor
        from scipy.sparse import issparse

        if not issparse(system):
            raise ValueError("system must be a sparse matrix")
        self._shape = system.shape
        self._dtype = system.dtype
        n_reduced = system.shape[0]
        if n_reduced <= 1:
            self._cluster_solves: list = []
            self._weights = np.ones(1)
            self._jacobi_fallback = np.zeros(1)
            self._has_jacobi_fallback = False
            self._n_jobs = 1
            return
        active_arr = np.asarray(active_indices, dtype=int)
        n_active = int(len(active_arr))
        last_active_pos = n_active - 1
        active_pos: dict[int, int] = {int(full): a for a, full in enumerate(active_arr)}
        cluster_entries: list[tuple[np.ndarray, tuple, np.ndarray]] = []
        counts = np.zeros(n_reduced, dtype=float)
        for cluster in clusters:
            reduced: list[int] = []
            for g in cluster:
                g = int(g)
                a = active_pos.get(g)
                if a is None or a >= last_active_pos:
                    continue
                reduced.append(a)
            if len(reduced) < 2:
                continue
            reduced_arr = np.array(sorted(reduced), dtype=int)
            counts[reduced_arr] += 1.0
            j_local = system[np.ix_(reduced_arr, reduced_arr)]
            if hasattr(j_local, "toarray"):
                j_local = np.asarray(j_local.toarray(), dtype=float)
            else:
                j_local = np.asarray(j_local, dtype=float)
            m = len(reduced_arr)
            j_damped = j_local + float(damping) * np.eye(m, dtype=float)
            try:
                lu_piv = _lu_factor(j_damped)
                cluster_entries.append((reduced_arr, lu_piv))
            except (ValueError, np.linalg.LinAlgError):
                cluster_entries.append((reduced_arr, j_damped))
        self._cluster_solves = cluster_entries
        with np.errstate(divide="ignore", invalid="ignore"):
            self._weights = np.where(counts > 0, 1.0 / counts, 1.0)
        diag = system.diagonal()
        with np.errstate(divide="ignore", invalid="ignore"):
            self._jacobi_fallback = np.where(
                (counts == 0) & (np.abs(diag) > 1e-15), 1.0 / diag, 0.0
            )
        self._has_jacobi_fallback = bool(np.any(counts == 0))
        n_clusters = len(cluster_entries)
        if n_jobs == -1:
            import os as _os

            n_jobs = _os.cpu_count() or 4
        self._n_jobs = 1 if n_clusters < 100 else max(n_jobs, 1)

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    def matvec(self, x: np.ndarray) -> np.ndarray:
        from scipy.linalg import lu_solve as _lu_solve

        nx = np.asarray(x, dtype=float).ravel()
        y = np.zeros(self._shape[0], dtype=float)
        cluster_solves = self._cluster_solves

        def _solve_one(entry):
            members, lu_or_j = entry
            x_k = nx[members]
            if isinstance(lu_or_j, tuple):
                y_k = _lu_solve(lu_or_j, x_k)
            else:
                try:
                    y_k = np.linalg.solve(lu_or_j, x_k)
                except np.linalg.LinAlgError:
                    y_k = np.linalg.lstsq(lu_or_j, x_k, rcond=None)[0]
            return (members, y_k)

        if self._n_jobs > 1 and len(cluster_solves) > 200:
            from concurrent.futures import ThreadPoolExecutor

            n = len(cluster_solves)
            chunk_size = max(1, n // self._n_jobs)
            chunks = [
                cluster_solves[i : i + chunk_size] for i in range(0, n, chunk_size)
            ]

            def _solve_chunk(entries):
                y_local = np.zeros(self._shape[0], dtype=float)
                for members, lu_or_j in entries:
                    x_k = nx[members]
                    if isinstance(lu_or_j, tuple):
                        y_k = _lu_solve(lu_or_j, x_k)
                    else:
                        try:
                            y_k = np.linalg.solve(lu_or_j, x_k)
                        except np.linalg.LinAlgError:
                            y_k = np.linalg.lstsq(lu_or_j, x_k, rcond=None)[0]
                    y_local[members] += self._weights[members] * y_k
                return y_local

            with ThreadPoolExecutor(max_workers=self._n_jobs) as pool:
                for y_chunk in pool.map(_solve_chunk, chunks):
                    y += y_chunk
        else:
            for entry in cluster_solves:
                members, y_k = _solve_one(entry)
                y[members] += self._weights[members] * y_k
        if self._has_jacobi_fallback:
            y += self._jacobi_fallback * nx
        return y


def build_schwarz_preconditioner(
    *,
    system: object,
    clusters: list[np.ndarray],
    active_indices: np.ndarray,
    damping: float = 1e-06,
    n_jobs: int = 1,
) -> SchwarzPreconditioner:
    if len(clusters) == 0:
        raise ValueError("clusters must be non-empty")
    return SchwarzPreconditioner(
        system=system,
        clusters=clusters,
        active_indices=np.asarray(active_indices, dtype=int),
        damping=float(damping),
        n_jobs=n_jobs,
    )
