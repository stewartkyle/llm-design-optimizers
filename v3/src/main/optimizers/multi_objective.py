"""
Multi-objective optimization helpers for the Pareto-front optimizers.

Provides:
- Two evaluator classes that wrap a BridgeOptimizer (and optionally cross-sim)
  into a single callable returning a 2-element objective vector.
- Non-dominated sorting and crowding distance for NSGA-II selection.
- Closed-form 2D hypervolume for tracking convergence.
- Pareto archive update helper used by the SA and LLM optimizers.

All objective vectors are "maximize all" — minimization objectives like
material cost or drag are stored as their negation. Invalid designs return
INVALID_OBJECTIVES (both components -inf) and never join the Pareto front.
The first component of the objective vector is the primary "capacity"
objective every evaluator puts first — bridge load capacity, or wing lift —
which valid designs make strictly positive; we use this fact to test
validity cheaply (see is_invalid).
"""

from typing import Any, List, Tuple
from simulations.rigid_body import BridgeSimulation

import numpy as np


INVALID_OBJECTIVES = np.array([-np.inf, -np.inf], dtype=float)


def is_invalid(objectives: np.ndarray) -> bool:
    """A design is invalid iff its primary objective (first axis) is non-positive.

    Axis 0 is the capacity objective every evaluator puts first: bridge load
    capacity, or wing lift. Valid designs make it strictly positive, so a
    non-positive value flags either a hard failure (INVALID_OBJECTIVES, -inf)
    or a degenerate design carrying no information for that axis (zero load /
    zero or negative lift). Both are excluded from the Pareto front.
    """
    return bool(objectives[0] <= 0)


# ----- Evaluators -----------------------------------------------------------

class BridgeLoadCostEvaluator:
    """Bridge-only multi-objective evaluator: (load_capacity, -material_cost).

    Cheap: one BridgeSimulation.evaluate per call plus a trivial cost sum.
    Cost is negated so that "higher is better" holds for both objectives.
    """

    objective_pair = 'load_cost'
    objective_labels = ('load_capacity', 'neg_material_cost')

    def __init__(self, bridge_opt: Any):
        self.bridge_opt = bridge_opt
        # Cost weights from BridgeSimulation material constants
        self._cost_a = BridgeSimulation.MATERIAL_A['cost']
        self._cost_b = BridgeSimulation.MATERIAL_B['cost']

    def __call__(self, pixel_array: np.ndarray) -> np.ndarray:
        load = self.bridge_opt.evaluate(pixel_array)
        if load <= 0:
            return INVALID_OBJECTIVES.copy()

        material_a = float(np.sum(pixel_array == 1))
        material_b = float(np.sum(pixel_array == 2))
        cost = material_a * self._cost_a + material_b * self._cost_b
        return np.array([float(load), -cost], dtype=float)


class BridgeLoadWindEvaluator:
    """Cross-sim multi-objective evaluator: (load_capacity, wind_safety_margin).

    Expensive: each call runs a static bridge eval AND a full LBM cross-sim
    plus wind-stress evaluation. wind_safety_margin = max(0, 1 - max_stress_ratio)
    after applying wind forces, capped at [0, 1]. Returns INVALID_OBJECTIVES if
    the bridge fails its static validity check.
    """

    objective_pair = 'load_wind'
    objective_labels = ('load_capacity', 'wind_safety_margin')

    def __init__(self, bridge_opt: Any, reynolds: float, lbm_max_iter: int):
        self.bridge_opt = bridge_opt
        self.reynolds = float(reynolds)
        self.lbm_max_iter = int(lbm_max_iter)

    def __call__(self, pixel_array: np.ndarray) -> np.ndarray:
        load = self.bridge_opt.evaluate(pixel_array)
        if load <= 0:
            return INVALID_OBJECTIVES.copy()

        # Lazy import to keep this module free of UI/Streamlit dependencies
        # at module load time (cross_sim is in ui/ but is pure-Python).
        from ui.cross_sim import (
            run_cross_simulation, compute_wind_forces, evaluate_wind_stress,
            translate_field_to_bridge_coords,
        )

        result = run_cross_simulation(
            design=pixel_array, reynolds=self.reynolds,
            max_iter=self.lbm_max_iter,
        )
        fx_fluid, fy_fluid = compute_wind_forces(result['simulation'], result['obstacle'])
        fx = translate_field_to_bridge_coords(fx_fluid, result['offset'])
        fy = translate_field_to_bridge_coords(fy_fluid, result['offset'])
        ws = evaluate_wind_stress(self.bridge_opt, pixel_array, fx, fy)

        return np.array([float(load), float(ws['safety_margin'])], dtype=float)


class WingLiftDragEvaluator:
    """Wing multi-objective evaluator: (lift, -drag).

    Maximize lift and minimize drag (drag is negated to fit the maximize-all
    convention; the lift-to-drag ratio falls out as the slope of the front).
    Each call runs one LBM evaluation through the wrapped WingOptimizer.

    Validity asymmetry vs. the bridge evaluators: a structurally valid wing
    can produce zero or negative lift (a plate at zero/negative angle of
    attack), and now that single-objective fitness is the L/D ratio the scalar
    WingOptimizer.evaluate() return is no longer a reliable -1.0 invalid
    sentinel. So structural validity is read from WingOptimizer.get_metrics()
    ('valid' is False iff the connectivity / material-budget / design-space
    check failed). On top of that gate, non-positive lift is treated as
    invalid: a wing that generates no lift is out of scope for a
    lift-maximizing front, exactly as a bridge that carries no load is. This
    keeps the axis-0 > 0 validity invariant (see is_invalid) true for wings.
    """

    objective_pair = 'lift_drag'
    objective_labels = ('lift', 'neg_drag')

    def __init__(self, wing_opt: Any):
        self.wing_opt = wing_opt

    def __call__(self, pixel_array: np.ndarray) -> np.ndarray:
        # Runs the LBM solve and refreshes the optimizer's metrics/validity.
        self.wing_opt.evaluate(pixel_array)
        metrics = self.wing_opt.get_metrics()
        if not metrics.get('valid', True):
            return INVALID_OBJECTIVES.copy()

        lift = float(metrics['lift_force'])
        drag = float(metrics['drag_force'])
        if lift <= 0:
            return INVALID_OBJECTIVES.copy()
        return np.array([lift, -drag], dtype=float)


# ----- Pareto helpers -------------------------------------------------------

def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """True if `a` Pareto-dominates `b` (all-better-or-equal AND any-strictly-better).

    Both vectors are "maximize all".
    """
    return bool(np.all(a >= b) and np.any(a > b))


def non_dominated_sort(F: np.ndarray) -> List[np.ndarray]:
    """NSGA-II non-dominated sorting.

    Args:
        F: (n_individuals, n_objectives) array. Higher is better on every axis.

    Returns:
        List of fronts. Each front is an int array of indices into F. Front 0
        is the Pareto-optimal set; front 1 is what would be Pareto-optimal
        without front 0; and so on.
    """
    n = len(F)
    dominated_by = [[] for _ in range(n)]   # individuals dominated by i
    n_dominators = np.zeros(n, dtype=int)   # how many dominate i

    for i in range(n):
        for j in range(i + 1, n):
            if dominates(F[i], F[j]):
                dominated_by[i].append(j)
                n_dominators[j] += 1
            elif dominates(F[j], F[i]):
                dominated_by[j].append(i)
                n_dominators[i] += 1

    fronts = []
    current = np.where(n_dominators == 0)[0].tolist()
    while current:
        fronts.append(np.array(current, dtype=int))
        next_front = []
        for i in current:
            for j in dominated_by[i]:
                n_dominators[j] -= 1
                if n_dominators[j] == 0:
                    next_front.append(j)
        current = next_front
    return fronts


def crowding_distance(F: np.ndarray, front: np.ndarray) -> np.ndarray:
    """NSGA-II crowding distance for each member of `front`.

    Args:
        F: (n, n_obj) full objective matrix.
        front: index array into F.

    Returns:
        Distance array, same length as `front`. Boundary points get +inf.
    """
    m = len(front)
    if m == 0:
        return np.array([])
    if m <= 2:
        return np.full(m, np.inf)

    dist = np.zeros(m)
    n_obj = F.shape[1]
    for k in range(n_obj):
        vals = F[front, k]
        order = np.argsort(vals)
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        v_max = vals[order[-1]]
        v_min = vals[order[0]]
        # An entire front of INVALID_OBJECTIVES (-inf) yields NaN spread; skip.
        # Their crowding tiebreaker is irrelevant since the front is ranked last.
        if not (np.isfinite(v_max) and np.isfinite(v_min)):
            continue
        spread = v_max - v_min
        if spread == 0:
            continue
        for i in range(1, m - 1):
            dist[order[i]] += (vals[order[i + 1]] - vals[order[i - 1]]) / spread
    return dist


def hypervolume_2d(front_objectives: np.ndarray, ref_point: np.ndarray) -> float:
    """Closed-form 2D hypervolume.

    Args:
        front_objectives: (k, 2) array of non-dominated points (maximize-all).
        ref_point: shape (2,). Reference point, dominated by all front members.

    Returns:
        Total 2D area (rectangles) dominated by the front and bounded below by
        ref_point. Zero if no points dominate the ref point.
    """
    if len(front_objectives) == 0:
        return 0.0

    # Filter out points that don't dominate the ref point
    mask = (front_objectives[:, 0] > ref_point[0]) & (front_objectives[:, 1] > ref_point[1])
    pts = front_objectives[mask]
    if len(pts) == 0:
        return 0.0

    # Sort by f1 descending so we sweep from best-f1 to worst-f1
    order = np.argsort(-pts[:, 0])
    pts = pts[order]
    hv = 0.0
    prev_f2 = ref_point[1]
    for p in pts:
        if p[1] > prev_f2:
            hv += (p[0] - ref_point[0]) * (p[1] - prev_f2)
            prev_f2 = p[1]
    return float(hv)


def update_archive(archive: List[Tuple[np.ndarray, np.ndarray]],
                   solution: np.ndarray, objectives: np.ndarray,
                   max_size: int = 100) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Insert (solution, objectives) into a Pareto archive if non-dominated.

    Removes any existing archive members the new candidate dominates. If the
    archive exceeds `max_size` after insertion, prunes by crowding distance
    (drops the most-crowded member).

    Returns the updated archive (may be the same list reference).
    """
    if is_invalid(objectives):
        return archive

    # Reject if dominated by any existing member; remove members it dominates.
    survivors = []
    is_dominated = False
    for sol, obj in archive:
        if dominates(obj, objectives):
            is_dominated = True
            break
        if not dominates(objectives, obj):
            survivors.append((sol, obj))
        # else: candidate dominates this member -> drop it (don't append)

    if is_dominated:
        # Safe to discard `survivors`: by transitivity of Pareto dominance, no
        # archive member the candidate dominated can coexist with one that
        # dominates the candidate.
        return archive

    survivors.append((solution.copy(), objectives.copy()))

    if len(survivors) > max_size:
        # Prune by crowding distance
        F = np.array([obj for _, obj in survivors])
        fronts = non_dominated_sort(F)
        # All survivors are non-dominated by each other (by construction), so
        # there should be exactly one front. Use crowding distance to pick the
        # member with the smallest crowding distance (most crowded) and drop it.
        front = fronts[0]
        dists = crowding_distance(F, front)
        worst = int(front[np.argmin(dists)])
        survivors = [s for i, s in enumerate(survivors) if i != worst]

    return survivors


def archive_extremes(archive: List[Tuple[np.ndarray, np.ndarray]]) -> dict:
    """Summary stats of a Pareto archive (used by LLM feedback prompts)."""
    if not archive:
        return {'size': 0}
    F = np.array([obj for _, obj in archive])
    return {
        'size': len(archive),
        'max_f1': float(np.max(F[:, 0])),
        'max_f2': float(np.max(F[:, 1])),
        'min_f1': float(np.min(F[:, 0])),
        'min_f2': float(np.min(F[:, 1])),
    }
