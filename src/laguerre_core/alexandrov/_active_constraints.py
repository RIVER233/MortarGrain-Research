from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class ActiveComponent:
    positions: np.ndarray
    anchored: bool
    pinned_position: int | None

    @property
    def free_positions(self) -> np.ndarray:
        if self.pinned_position is None:
            return self.positions
        return self.positions[self.positions != self.pinned_position]


@dataclass(frozen=True)
class ActiveConstraintPlan:
    components: tuple[ActiveComponent, ...]

    @property
    def has_anchors(self) -> bool:
        return any((component.anchored for component in self.components))

    @property
    def is_legacy_single_gauge(self) -> bool:
        return (
            len(self.components) == 1
            and (not self.components[0].anchored)
            and (self.components[0].pinned_position is not None)
        )


class IncompatibleComponentResidualError(ValueError):
    def __init__(
        self, *, component_positions: np.ndarray, residual_sum: float, tolerance: float
    ) -> None:
        self.component_positions = np.asarray(component_positions, dtype=int)
        self.residual_sum = float(residual_sum)
        self.tolerance = float(tolerance)
        super().__init__(
            f"incompatible_component_residual: unanchored active component (size={len(self.component_positions)}, first_position={(int(self.component_positions[0]) if len(self.component_positions) else -1)}) has residual sum {self.residual_sum:.6e} outside tolerance {self.tolerance:.6e}"
        )


def require_compatible_component_residuals(
    plan: ActiveConstraintPlan, residual_active: np.ndarray, *, atol: float = 1e-12
) -> None:
    residual = np.asarray(residual_active, dtype=float)
    for component in plan.components:
        if component.anchored:
            continue
        values = residual[component.positions]
        scale = max(1.0, float(np.max(np.abs(values))) if values.size else 0.0)
        tolerance = float(atol) * max(1, len(values)) * scale
        residual_sum = float(np.sum(values))
        if (
            not np.all(np.isfinite(values))
            or not np.isfinite(residual_sum)
            or abs(residual_sum) > tolerance
        ):
            raise IncompatibleComponentResidualError(
                component_positions=component.positions,
                residual_sum=residual_sum,
                tolerance=tolerance,
            )


def center_unanchored_component_steps(
    delta_active: np.ndarray, plan: ActiveConstraintPlan
) -> None:
    for component in plan.components:
        if component.pinned_position is None or len(component.positions) == 0:
            continue
        delta_active[component.positions] -= float(
            np.mean(delta_active[component.positions])
        )


def resolve_frozen_overrides(
    *,
    active_mask: np.ndarray,
    initial_weights: np.ndarray,
    frozen_weights: np.ndarray | None,
) -> dict[int, float]:
    active = np.asarray(active_mask, dtype=bool)
    initial = np.asarray(initial_weights, dtype=float)
    if active.ndim != 1 or initial.ndim != 1 or len(active) != len(initial):
        raise ValueError("active_mask and initial_weights must be matching 1-D arrays")
    if frozen_weights is None:
        frozen = initial
    else:
        frozen = np.asarray(frozen_weights, dtype=float)
        if frozen.ndim != 1 or len(frozen) != len(initial):
            raise ValueError("frozen_weights must match initial_weights length")
    return {int(index): float(frozen[index]) for index in np.flatnonzero(~active)}


def build_active_constraint_plan(
    jacobian_active: csr_matrix, *, atol: float = 1e-12
) -> ActiveConstraintPlan:
    jac = jacobian_active.tocsr()
    n = int(jac.shape[0])
    if n == 0:
        return ActiveConstraintPlan(components=())
    n_components, labels = connected_components(jac, directed=False, return_labels=True)
    row_anchor = np.asarray(jac.sum(axis=1), dtype=float).ravel()
    scale = max(float(np.max(np.abs(jac.diagonal()))), 1.0)
    anchor_tol = float(atol) * scale
    components: list[ActiveComponent] = []
    for label in range(int(n_components)):
        positions = np.flatnonzero(labels == label).astype(int)
        anchored = bool(np.any(row_anchor[positions] > anchor_tol))
        pinned_position = None if anchored else int(positions[-1])
        components.append(
            ActiveComponent(
                positions=positions, anchored=anchored, pinned_position=pinned_position
            )
        )
    return ActiveConstraintPlan(components=tuple(components))


def apply_weight_step(
    *,
    weights: np.ndarray,
    delta: np.ndarray,
    scale: float,
    frozen_overrides: dict[int, float] | None = None,
    frozen_offsets: dict[int, tuple[int, float, float]] | None = None,
) -> np.ndarray:
    trial = np.asarray(weights, dtype=float) + float(scale) * np.asarray(
        delta, dtype=float
    )
    frozen = frozen_overrides or {}
    if frozen:
        for index, value in frozen.items():
            trial[int(index)] = float(value)
        if not frozen_offsets:
            return trial
    offsets = frozen_offsets or {}
    if offsets:
        for index, (member, _offset, floor) in offsets.items():
            _x = float(weights[int(index)]) + (
                float(trial[int(member)]) - float(weights[int(member)])
            )
            _tau = 0.05 * (abs(float(floor)) + 1e-06)
            trial[int(index)] = softplus_floor(_x, float(floor), _tau)
            if trial[int(index)] < float(floor):
                trial[int(index)] = float(floor)
        return trial
    if trial.size:
        trial -= float(np.mean(trial))
    return trial


def reduce_lockstep_jacobian(
    *,
    jacobian: csr_matrix,
    frozen_offsets: dict[int, tuple[int, float, float]] | None,
    exclude_offsets: frozenset[int] | None = None,
) -> csr_matrix:
    offsets = frozen_offsets or {}
    if not offsets:
        return jacobian
    excluded = exclude_offsets or frozenset()
    jac = jacobian.tocsr()
    n = int(jac.shape[0])
    remap = np.arange(n, dtype=np.int64)
    for anchor, (member, _offset, _floor) in offsets.items():
        if int(anchor) in excluded:
            continue
        remap[int(anchor)] = int(member)
    for _ in range(len(offsets) + 1):
        _next = remap[remap]
        if np.array_equal(_next, remap):
            break
        remap = _next
    coo = jac.tocoo()
    merged = coo_matrix(
        (coo.data, (remap[coo.row], remap[coo.col])), shape=jac.shape, dtype=float
    ).tocsr()
    if excluded:
        _rows = np.fromiter(excluded, dtype=np.int64, count=len(excluded))
        merged = merged.tolil()
        merged[_rows, :] = 0.0
        merged[:, _rows] = 0.0
        merged = merged.tocsr()
    merged.eliminate_zeros()
    return merged


def apply_soft_pin_penalty(
    *,
    jacobian: csr_matrix,
    residual: np.ndarray,
    weights: np.ndarray,
    soft_pins: dict[int, tuple[int, float, float]] | None,
) -> tuple[csr_matrix, np.ndarray]:
    pins = soft_pins or {}
    r = np.asarray(residual, dtype=float).copy()
    if not pins:
        return (jacobian, r)
    w = np.asarray(weights, dtype=float)
    jac = jacobian.tocsr().copy().tolil()
    for anchor, (member, offset, lam) in pins.items():
        a = int(anchor)
        m = int(member)
        lam = float(lam)
        dev = float(w[a]) - float(w[m]) - float(offset)
        jac[a, a] = jac[a, a] + lam
        jac[m, m] = jac[m, m] + lam
        jac[a, m] = jac[a, m] - lam
        jac[m, a] = jac[m, a] - lam
        r[a] -= lam * dev
        r[m] += lam * dev
    return (jac.tocsr(), r)


def reduce_lockstep_residual(
    *,
    residual: np.ndarray,
    frozen_offsets: dict[int, tuple[int, float, float]] | None,
    exclude_offsets: frozenset[int] | None = None,
) -> np.ndarray:
    offsets = frozen_offsets or {}
    if not offsets:
        return np.asarray(residual, dtype=float).copy()
    excluded = exclude_offsets or frozenset()
    r = np.asarray(residual, dtype=float).copy()
    for anchor, (member, _offset, _floor) in offsets.items():
        if int(anchor) not in excluded:
            r[int(member)] += r[int(anchor)]
    return r


def softplus_floor(x, floor: float, tau: float):
    tau_val = max(float(tau), 1e-300)
    z = (np.asarray(x, dtype=float) - float(floor)) / tau_val
    out = np.logaddexp(0.0, z) * tau_val + float(floor)
    if np.ndim(x) == 0:
        return float(out)
    return out


def is_floor_binding(x: float, floor: float, tau: float = 0.0) -> bool:
    return bool(float(x) <= float(floor) + 2.0 * float(tau))


def normalize_initial_weights(
    weights: np.ndarray, *, frozen_overrides: dict[int, float] | None = None
) -> np.ndarray:
    result = np.asarray(weights, dtype=float).copy()
    frozen = frozen_overrides or {}
    if frozen:
        for index, value in frozen.items():
            result[int(index)] = float(value)
        return result
    if result.size:
        result -= float(np.mean(result))
    return result


def shift_anchor_weights(
    *,
    weights: np.ndarray,
    anchor_baseline: np.ndarray,
    anchor_member_gid: np.ndarray,
    member_delta: np.ndarray,
    n_total: int,
) -> np.ndarray:
    out = np.asarray(weights, dtype=float).copy()
    _base = np.asarray(anchor_baseline, dtype=float)
    _delta = np.asarray(member_delta, dtype=float)
    for k, member in enumerate(np.asarray(anchor_member_gid, dtype=int).tolist()):
        anchor_idx = int(n_total) - len(anchor_member_gid) + k
        out[anchor_idx] = _base[anchor_idx] + _delta[int(member)]
    return out


def sanitize_chain_pre_grow(
    *,
    re_weights: np.ndarray,
    baseline: np.ndarray,
    member_gids: np.ndarray,
    anchor_member_gid: np.ndarray,
    n_total: int,
    rel_clip: float = 2.0,
) -> np.ndarray | None:
    _base = np.asarray(baseline, dtype=float)
    _re = np.asarray(re_weights, dtype=float)
    out = _base.copy()
    _members = np.asarray(member_gids, dtype=int).tolist()
    if not _members:
        return out
    _delta = _re - _base
    for m in _members:
        _d = float(_delta[int(m)])
        if not np.isfinite(_d) or abs(_d) > float(rel_clip) * abs(_base[int(m)]):
            return None
        out[int(m)] = _base[int(m)] + _d
    for k, m in enumerate(np.asarray(anchor_member_gid, dtype=int).tolist()):
        anchor_idx = int(n_total) - len(anchor_member_gid) + k
        out[anchor_idx] = _base[anchor_idx] + _delta[int(m)]
    return out
