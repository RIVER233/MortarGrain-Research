from __future__ import annotations
import os
from typing import Any
import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import splu, spsolve

__all__ = [
    "BACKEND_ENV",
    "backend_name",
    "cholmod_available",
    "direct_solve",
    "direct_factor",
]
BACKEND_ENV = "LAGUERRE_DIRECT_SOLVER"
_CHOLMOD: tuple[bool, Any] | None = None


def _cholmod() -> Any | None:
    global _CHOLMOD
    if _CHOLMOD is None:
        try:
            from sksparse import cholmod

            _CHOLMOD = (True, cholmod)
        except Exception:
            _CHOLMOD = (False, None)
    return _CHOLMOD[1]


def cholmod_available() -> bool:
    return _cholmod() is not None


def backend_name() -> str:
    mode = os.environ.get(BACKEND_ENV, "auto").strip().lower()
    if mode == "superlu":
        return "superlu"
    return "cholmod" if cholmod_available() else "superlu"


_SYMMETRY_RTOL = 1e-12


def _spd_compatible(matrix, *, rtol: float = _SYMMETRY_RTOL) -> bool:
    if not issparse(matrix) or matrix.shape[0] != matrix.shape[1]:
        return False
    diag = np.asarray(matrix.diagonal(), dtype=float)
    if diag.size == 0 or not np.all(np.isfinite(diag)) or float(diag.min()) <= 0.0:
        return False
    difference = (matrix - matrix.T).tocsc()
    if difference.nnz == 0:
        return True
    scale = float(abs(matrix).max()) if matrix.nnz else 0.0
    if not np.isfinite(scale) or scale <= 0.0:
        return False
    return float(abs(difference).max()) <= rtol * scale


class _Factor:
    __slots__ = ("_factor", "backend")

    def __init__(self, factor, backend: str) -> None:
        self._factor = factor
        self.backend = backend

    def solve(self, rhs, trans: str = "N"):
        if self.backend == "superlu":
            return self._factor.solve(rhs, trans)
        return np.asarray(self._factor.solve(np.asarray(rhs, dtype=float)), dtype=float)


def direct_factor(matrix):
    mat = matrix.tocsc() if issparse(matrix) else matrix
    if backend_name() == "cholmod" and _spd_compatible(mat):
        cholmod = _cholmod()
        try:
            factor = cholmod.CholeskyFactor(mat, order="default")
            factor.factorize(mat)
            return _Factor(factor, "cholmod")
        except Exception:
            pass
    return _Factor(splu(mat), "superlu")


def direct_solve(matrix, rhs) -> np.ndarray:
    mat = matrix.tocsc() if issparse(matrix) else matrix
    if backend_name() == "cholmod" and _spd_compatible(mat):
        cholmod = _cholmod()
        try:
            factor = cholmod.CholeskyFactor(mat, order="default")
            factor.factorize(mat)
            return np.asarray(factor.solve(np.asarray(rhs, dtype=float)), dtype=float)
        except Exception:
            pass
    return np.asarray(spsolve(mat, rhs), dtype=float)
