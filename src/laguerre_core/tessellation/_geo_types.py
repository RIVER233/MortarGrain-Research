from __future__ import annotations
import bisect
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
import numpy as np

FACE_MATCH_TOL = 5e-05
PSEUDO_INV_RCOND = 1e-10


@dataclass(frozen=True)
class DifferentiableGeometrySnapshot:
    volumes: np.ndarray
    morphology: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    payload: Any | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "volume_count": int(len(self.volumes)),
            "volume_total": float(np.sum(self.volumes)) if len(self.volumes) else 0.0,
            "volume_min": float(np.min(self.volumes)) if len(self.volumes) else 0.0,
            "volume_max": float(np.max(self.volumes)) if len(self.volumes) else 0.0,
            "morphology_metrics": {
                key: {
                    "count": int(len(values)),
                    "finite_count": int(np.sum(np.isfinite(values))),
                }
                for key, values in self.morphology.items()
            },
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DifferentiableGeometryJacobian:
    volume_wrt_points: np.ndarray
    volume_wrt_weights: np.ndarray
    morphology_wrt_points: dict[str, np.ndarray] = field(default_factory=dict)
    morphology_wrt_weights: dict[str, np.ndarray] = field(default_factory=dict)


class _SparseRowView:
    __slots__ = ("_table", "_i")

    def __init__(self, table: _SparseRowTable, row_index: int) -> None:
        self._table = table
        self._i = int(row_index)

    @property
    def _slice(self) -> slice:
        return slice(self._table.indptr[self._i], self._table.indptr[self._i + 1])

    def items(self):
        ind = self._table.indices
        data = self._table.data
        for k in range(self._table.indptr[self._i], self._table.indptr[self._i + 1]):
            yield (int(ind[k]), data[k])

    def keys(self):
        ind = self._table.indices
        return (
            int(ind[k])
            for k in range(self._table.indptr[self._i], self._table.indptr[self._i + 1])
        )

    def values(self):
        data = self._table.data
        return (
            data[k]
            for k in range(self._table.indptr[self._i], self._table.indptr[self._i + 1])
        )

    def __iter__(self):
        return self.keys()

    def __len__(self) -> int:
        return int(self._table.indptr[self._i + 1] - self._table.indptr[self._i])

    def __bool__(self) -> bool:
        return len(self) > 0

    def __contains__(self, seed: object) -> bool:
        return self._find(int(seed)) >= 0

    def __getitem__(self, seed: int):
        k = self._find(int(seed))
        if k < 0:
            raise KeyError(seed)
        return self._table.data[k]

    def get(self, seed: int, default=None):
        k = self._find(int(seed))
        if k < 0:
            return default
        return self._table.data[k]

    def _find(self, seed: int) -> int:
        ind = self._table.indices
        lo = int(self._table.indptr[self._i])
        hi = int(self._table.indptr[self._i + 1])
        pos = bisect.bisect_left(ind, seed, lo, hi)
        if pos < hi and int(ind[pos]) == seed:
            return int(pos)
        return -1

    def __repr__(self) -> str:
        return repr(dict(self.items()))


class _SparseRowTable:
    __slots__ = ("n", "indptr", "indices", "data")

    def __init__(
        self, n: int, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray
    ) -> None:
        self.n = int(n)
        self.indptr = indptr
        self.indices = indices
        self.data = data

    @classmethod
    def from_coo(
        cls, n: int, cells: Sequence[int], seeds: Sequence[int], values: np.ndarray
    ) -> _SparseRowTable:
        cells_arr = np.asarray(cells, dtype=np.int32)
        seeds_arr = np.asarray(seeds, dtype=np.int32)
        order = np.lexsort((seeds_arr, cells_arr))
        cells_s = cells_arr[order]
        seeds_s = seeds_arr[order]
        vals_s = np.asarray(values, dtype=float)[order]
        counts = np.bincount(cells_s, minlength=n)
        indptr = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(counts, out=indptr[1:])
        return cls(n=n, indptr=indptr, indices=seeds_s, data=vals_s)

    @property
    def cells(self) -> np.ndarray:
        return np.repeat(
            np.arange(self.n, dtype=np.int32), np.diff(self.indptr.astype(np.int64))
        )

    def __len__(self) -> int:
        return self.n

    def __iter__(self):
        return (_SparseRowView(self, i) for i in range(self.n))

    def __getitem__(self, i: int) -> _SparseRowView:
        return _SparseRowView(self, int(i))

    def __repr__(self) -> str:
        return f"_SparseRowTable(n={self.n}, nnz={len(self.indices)})"


@dataclass(frozen=True)
class _FacePlane:
    vertex_indices: np.ndarray
    normal: np.ndarray
    rhs: float
    adjacent_cell: int
    source: str
    domain_plane_index: int = -1


@dataclass(frozen=True)
class _CellGeometryState:
    cell_id: int
    vertices: np.ndarray
    faces: tuple[_FacePlane, ...]
    vertex_incident_faces: tuple[np.ndarray, ...]
    volume_grad_vertices: np.ndarray
    morphology_values: dict[str, float]
    morphology_grad_vertices: dict[str, np.ndarray]


@dataclass
class _AnalyticGeometryPayload:
    points: np.ndarray
    weights: np.ndarray
    domain_spec: dict[str, Any]
    metric_keys: tuple[str, ...]
    cells_by_id: tuple[object | None, ...]
    domain_planes: tuple[tuple[np.ndarray, float], ...]
    cell_states: list[_CellGeometryState | None] = field(
        default_factory=list, repr=False
    )
    face_counts: np.ndarray | None = field(default=None, repr=False)


__all__ = [
    "FACE_MATCH_TOL",
    "PSEUDO_INV_RCOND",
    "DifferentiableGeometryJacobian",
    "DifferentiableGeometrySnapshot",
    "_FacePlane",
    "_CellGeometryState",
    "_AnalyticGeometryPayload",
]
