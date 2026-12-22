from __future__ import annotations
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import numpy as np
from laguerre_core.free_domain._clip import (
    ClipResult,
    FreeCells,
    body_volume_in_domain,
    box_domain_limits,
    clip_cells,
    free_domain_target_scale,
)
from laguerre_core.free_domain._obstacles import ObstacleSet

__all__ = [
    "FreeCell",
    "FreeCellList",
    "FreeDomainTessellation",
    "free_cells_from_arrays",
    "free_volumes",
    "free_domain_spec",
    "free_domain_target_scale",
]
_ZERO_FACE_AREA = 1e-30


def free_domain_spec(
    domain_spec: Mapping[str, object], obstacles: ObstacleSet
) -> dict[str, object]:
    from laguerre_core.packing.solver_core.geometry.domain_geometry import domain_volume

    spec = dict(domain_spec)
    spec["volume"] = float(domain_volume(spec)) - float(
        body_volume_in_domain(obstacles, box_domain_limits(spec)).sum()
    )
    return spec


def free_volumes(free: FreeCells, clip: ClipResult, n_seeds: int) -> np.ndarray:
    out = np.zeros(int(n_seeds), dtype=float)
    out[free.cell_ids] = clip.free_volume
    return out


class FreeCell:
    __slots__ = ("id", "volume", "vertices", "f0", "f1", "_fa", "_faces")

    def __init__(
        self,
        cell_id: int,
        volume: float,
        vertices: np.ndarray,
        f0: int,
        f1: int,
        face_arrays: tuple,
    ) -> None:
        self.id = cell_id
        self.volume = volume
        self.vertices = vertices
        self.f0 = int(f0)
        self.f1 = int(f1)
        self._fa = face_arrays
        self._faces: list[dict] | None = None

    @property
    def faces(self) -> list[dict]:
        if self._faces is None:
            adjacent, area = (self._fa[1], self._fa[2])
            self._faces = [
                {
                    "adjacent_cell": int(a),
                    "area": float(x) if x > 0.0 else _ZERO_FACE_AREA,
                }
                for a, x in zip(
                    adjacent[self.f0 : self.f1], area[self.f0 : self.f1], strict=True
                )
            ]
        return self._faces


class FreeCellList(list):
    __slots__ = ("face_arrays",)

    def __init__(self, cells, face_arrays: tuple) -> None:
        super().__init__(cells)
        self.face_arrays = face_arrays


def free_cells_from_arrays(arr: Mapping[str, object], clip: ClipResult) -> FreeCellList:
    n = int(arr["n_cells"])
    cell_ids = np.asarray(arr["cell_ids"], dtype=np.int64)
    vptr = np.asarray(arr["vert_ptrs"], dtype=np.int64)
    verts = np.asarray(arr["verts"], dtype=float)
    fptr = np.asarray(
        arr["face_pts"] if "face_pts" in arr else arr["face_ptrs"], dtype=np.int64
    )
    fadj = np.asarray(arr["face_adjacent"], dtype=np.int64)
    farea = np.asarray(clip.face_free_area, dtype=float)
    owner = np.repeat(cell_ids, np.diff(fptr))
    face_arrays = (owner, fadj, farea)
    cells = FreeCellList([], face_arrays)
    for ci in range(n):
        v0, v1 = (int(vptr[ci]), int(vptr[ci + 1]))
        cells.append(
            FreeCell(
                int(cell_ids[ci]),
                float(clip.free_volume[ci]),
                verts[v0:v1],
                int(fptr[ci]),
                int(fptr[ci + 1]),
                face_arrays,
            )
        )
    return cells


@dataclass
class FreeDomainTessellation:
    obstacles: ObstacleSet
    n_threads: int = 0
    tess_threads: int = 0
    n_evals: int = 0
    wall_tess_s: float = 0.0
    wall_clip_s: float = 0.0
    last_free_volume: np.ndarray | None = None
    last_cell_ids: np.ndarray | None = None
    last_free_cells: object | None = None
    last_ledger_gap: float = 0.0
    stats: dict = field(default_factory=dict)
    monitor: object | None = None
    ledger_tol: float = 1e-07
    max_attempts: int = 3
    retry_fastfail: bool = True
    fastfail_factor: float = 10.0
    n_tess_retries: int = 0
    n_fastfail_skips: int = 0
    worst_ledger_gap_rel: float = 0.0
    worst_discarded_gap_rel: float = 0.0
    ledger_split: bool = True
    ledger_surplus_rel: float = 0.0
    ledger_deficit_rel: float = 0.0
    ledger_verdict: str = "ok"
    ledger_witness_bodies: int = 0
    last_ledger_witness: dict | None = None
    ledger_converged: bool = True

    def evaluate(
        self, points: np.ndarray, weights: np.ndarray, domain_spec: Mapping[str, object]
    ) -> tuple[list, ClipResult]:
        from laguerre_core.tessellation.tessellation_backend import (
            _load_geogram_compute_cells_arrays,
        )

        pts = np.ascontiguousarray(points, dtype=float)
        wts = np.ascontiguousarray(weights, dtype=float)
        if len(pts) < 4:
            raise ValueError(
                f"AlexandrovBridge.evaluate needs >= 4 points for a 3D power diagram, got {len(pts)}"
            )
        want = float(domain_spec["volume"]) if "volume" in domain_spec else None
        backend = _load_geogram_compute_cells_arrays()
        first_gap_rel: float | None = None
        for attempt in range(max(int(self.max_attempts), 1)):
            t0 = time.time()
            arr = backend(pts, wts, dict(domain_spec), int(self.tess_threads))
            if not arr or int(arr.get("n_cells", 0)) == 0:
                raise RuntimeError(
                    f"geogram returned no cells for {len(pts)} points (degenerate point set); the ledger would be built from empty geometry"
                )
            t1 = time.time()
            free = FreeCells.from_backend(arr)
            clip = clip_cells(free, self.obstacles, n_threads=self.n_threads)
            t2 = time.time()
            self.wall_tess_s += t1 - t0
            self.wall_clip_s += t2 - t1
            gap = float(clip.free_volume.sum())
            gap_rel = 0.0 if want in (None, 0.0) else (gap - want) / abs(want)
            self.worst_ledger_gap_rel = max(self.worst_ledger_gap_rel, abs(gap_rel))
            self.ledger_surplus_rel = max(self.ledger_surplus_rel, gap_rel)
            self.ledger_deficit_rel = max(self.ledger_deficit_rel, -gap_rel)
            within = want is None or abs(gap_rel) <= float(self.ledger_tol)
            surplus = want is not None and gap_rel > 0.0
            if within or (self.ledger_split and surplus):
                self.last_ledger_gap = gap - (0.0 if want is None else want)
                self.ledger_converged = True
                self.ledger_verdict = "ok" if within else "surplus"
                break
            self.n_tess_retries += 1
            self.worst_discarded_gap_rel = max(
                self.worst_discarded_gap_rel, abs(gap_rel)
            )
            self.ledger_converged = False
            self.ledger_verdict = "surplus" if gap_rel > 0.0 else "deficit"
            if first_gap_rel is None:
                first_gap_rel = abs(gap_rel)
            if self.retry_fastfail and self._gap_is_systematic(
                gap_rel, first_gap_rel, attempt
            ):
                self.n_fastfail_skips += 1
                break
        cells = free_cells_from_arrays(arr, clip)
        self.n_evals += 1
        self.last_free_volume = free_volumes(free, clip, len(pts))
        self.last_cell_ids = free.cell_ids
        self.last_free_cells = free
        if self.ledger_witness_bodies > 0:
            from laguerre_core.free_domain._ledger_witness import witness_body_ledger
            from laguerre_core.packing.solver_core.geometry.domain_geometry import (
                domain_volume,
            )

            omega = float(domain_volume(domain_spec)) if "type" in domain_spec else None
            self.last_ledger_witness = witness_body_ledger(
                self.obstacles,
                free,
                clip,
                want=want,
                omega=omega,
                max_bodies=int(self.ledger_witness_bodies),
            )
        if self.monitor is not None:
            self.monitor(
                self.n_evals,
                self.last_free_volume,
                wts,
                self.wall_tess_s + self.wall_clip_s,
            )
        return (cells, clip)

    def _gap_is_systematic(
        self, gap_rel: float, first_gap_abs: float, attempt: int
    ) -> bool:
        far = abs(gap_rel) > float(self.fastfail_factor) * float(self.ledger_tol)
        if not far:
            return False
        if gap_rel > 0.0:
            return True
        return attempt >= 1 and abs(abs(gap_rel) - first_gap_abs) <= float(
            self.ledger_tol
        )

    def __call__(
        self,
        *,
        points: np.ndarray,
        weights: np.ndarray,
        domain_spec: Mapping[str, object],
        logger=None,
    ) -> Sequence[object]:
        cells, _ = self.evaluate(points, weights, domain_spec)
        return cells

    def report(self) -> dict:
        return {
            "n_evals": int(self.n_evals),
            "wall_tess_s": float(self.wall_tess_s),
            "wall_clip_s": float(self.wall_clip_s),
            "s_per_eval": float(
                (self.wall_tess_s + self.wall_clip_s) / max(self.n_evals, 1)
            ),
            "n_tess_retries": int(self.n_tess_retries),
            "retry_fastfail": bool(self.retry_fastfail),
            "fastfail_factor": float(self.fastfail_factor),
            "n_fastfail_skips": int(self.n_fastfail_skips),
            "ledger_split": bool(self.ledger_split),
            "ledger_converged": bool(self.ledger_converged),
            "ledger_verdict": str(self.ledger_verdict),
            "ledger_surplus_rel": float(self.ledger_surplus_rel),
            "ledger_deficit_rel": float(self.ledger_deficit_rel),
            "ledger_witness_bodies": int(self.ledger_witness_bodies),
            "ledger_witness": self.last_ledger_witness,
            "worst_ledger_gap_rel": float(self.worst_ledger_gap_rel),
            "worst_discarded_gap_rel": float(self.worst_discarded_gap_rel),
            "tess_threads": int(self.tess_threads),
        }
