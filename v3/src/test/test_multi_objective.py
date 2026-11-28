"""
Tests for multi-objective Pareto optimization.

Validates the Pareto helpers (non-dominated sort, crowding distance, hypervolume,
archive update) against textbook examples, and runs short multi-objective
optimization smoke tests for GA and SA using a synthetic evaluator.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from optimizers import multi_objective as mo
from optimizers.genetic_algorithm import GeneticAlgorithm
from optimizers.simulated_annealing import SimulatedAnnealing


class TestDominance:
    def test_strict_dominance(self):
        a = np.array([2.0, 1.0])
        b = np.array([1.0, 1.0])
        assert mo.dominates(a, b)
        assert not mo.dominates(b, a)

    def test_no_dominance_when_equal(self):
        a = np.array([1.0, 1.0])
        b = np.array([1.0, 1.0])
        assert not mo.dominates(a, b)
        assert not mo.dominates(b, a)

    def test_no_dominance_when_incomparable(self):
        a = np.array([2.0, 1.0])
        b = np.array([1.0, 2.0])
        assert not mo.dominates(a, b)
        assert not mo.dominates(b, a)


class TestNonDominatedSort:
    def test_single_front(self):
        """All points incomparable -> single front."""
        F = np.array([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]])
        fronts = mo.non_dominated_sort(F)
        assert len(fronts) == 1
        assert sorted(fronts[0].tolist()) == [0, 1, 2, 3]

    def test_two_fronts(self):
        """One dominated point -> two fronts."""
        F = np.array([[3.0, 3.0], [1.0, 1.0]])
        fronts = mo.non_dominated_sort(F)
        assert len(fronts) == 2
        assert fronts[0].tolist() == [0]
        assert fronts[1].tolist() == [1]

    def test_chain(self):
        """Points in a chain: each dominates the next -> N fronts."""
        F = np.array([[4.0, 4.0], [3.0, 3.0], [2.0, 2.0], [1.0, 1.0]])
        fronts = mo.non_dominated_sort(F)
        assert len(fronts) == 4


class TestCrowdingDistance:
    def test_boundary_points_infinite(self):
        F = np.array([[1.0, 4.0], [2.0, 3.0], [3.0, 2.0], [4.0, 1.0]])
        front = np.array([0, 1, 2, 3])
        d = mo.crowding_distance(F, front)
        # Two extremes (lowest f1 and highest f1) should be inf
        assert np.isinf(d[0])
        assert np.isinf(d[3])
        # Interior points should be finite and positive
        assert np.isfinite(d[1]) and d[1] > 0
        assert np.isfinite(d[2]) and d[2] > 0


class TestHypervolume:
    def test_empty_front_zero_hv(self):
        assert mo.hypervolume_2d(np.empty((0, 2)), np.array([0.0, 0.0])) == 0.0

    def test_single_point_rectangle(self):
        front = np.array([[3.0, 4.0]])
        ref = np.array([0.0, 0.0])
        assert mo.hypervolume_2d(front, ref) == 12.0

    def test_two_points(self):
        """Two non-dominated points form an L-shaped staircase."""
        front = np.array([[3.0, 1.0], [1.0, 3.0]])
        ref = np.array([0.0, 0.0])
        # Sorted by f1 desc: (3,1) then (1,3).
        # First contributes 3 * 1 = 3. Second contributes (1-0) * (3-1) = 2.
        assert mo.hypervolume_2d(front, ref) == 5.0

    def test_below_ref_excluded(self):
        front = np.array([[2.0, 2.0], [-1.0, 5.0]])
        ref = np.array([0.0, 0.0])
        # Only (2, 2) is above the ref point.
        assert mo.hypervolume_2d(front, ref) == 4.0


class TestUpdateArchive:
    def test_invalid_objectives_rejected(self):
        archive = []
        sol = np.zeros((4, 4), dtype=int)
        archive = mo.update_archive(archive, sol, mo.INVALID_OBJECTIVES)
        assert archive == []

    def test_dominated_candidate_rejected(self):
        archive = [(np.zeros((4, 4), dtype=int), np.array([3.0, 3.0]))]
        archive = mo.update_archive(
            archive, np.ones((4, 4), dtype=int), np.array([1.0, 1.0]))
        assert len(archive) == 1
        assert np.array_equal(archive[0][1], [3.0, 3.0])

    def test_dominating_candidate_replaces(self):
        archive = [
            (np.zeros((4, 4), dtype=int), np.array([1.0, 3.0])),
            (np.zeros((4, 4), dtype=int), np.array([3.0, 1.0])),
        ]
        archive = mo.update_archive(
            archive, np.ones((4, 4), dtype=int), np.array([3.0, 3.0]))
        assert len(archive) == 1
        assert np.array_equal(archive[0][1], [3.0, 3.0])

    def test_incomparable_candidate_added(self):
        archive = [(np.zeros((4, 4), dtype=int), np.array([3.0, 1.0]))]
        archive = mo.update_archive(
            archive, np.ones((4, 4), dtype=int), np.array([1.0, 3.0]))
        assert len(archive) == 2

    def test_archive_size_capped_by_crowding(self):
        archive = []
        # Add 5 incomparable points along a line; cap at 3 -> drops most-crowded.
        sol = np.zeros((2, 2), dtype=int)
        for f1, f2 in [(1.0, 5.0), (2.0, 4.0), (3.0, 3.0), (4.0, 2.0), (5.0, 1.0)]:
            archive = mo.update_archive(archive, sol, np.array([f1, f2]), max_size=3)
        assert len(archive) == 3
        # Boundary points must survive (highest f1 and highest f2)
        objectives = np.array([obj for _, obj in archive])
        assert np.max(objectives[:, 0]) >= 5.0
        assert np.max(objectives[:, 1]) >= 5.0


class TestArchiveExtremes:
    def test_empty(self):
        ext = mo.archive_extremes([])
        assert ext['size'] == 0

    def test_populated(self):
        archive = [
            (np.zeros((1, 1), dtype=int), np.array([1.0, 5.0])),
            (np.zeros((1, 1), dtype=int), np.array([3.0, 2.0])),
        ]
        ext = mo.archive_extremes(archive)
        assert ext['size'] == 2
        assert ext['max_f1'] == 3.0
        assert ext['max_f2'] == 5.0
        assert ext['min_f1'] == 1.0
        assert ext['min_f2'] == 2.0


class TestGAMultiObjectiveSmokeTest:
    """End-to-end NSGA-II run with a synthetic evaluator that always produces
    valid 2D objective vectors. Verifies the optimization machinery (selection,
    archive update, history recording) without depending on bridge sim feasibility.
    """

    def test_synthetic_pareto_front_grows(self):
        # Synthetic (maximize-all): f1 = pixel count, f2 = -sum of squared
        # distances from center. Maximizing f1 wants many pixels; maximizing
        # f2 wants pixels concentrated near the center -- so they conflict.
        h, w = 16, 32

        def fake_evaluator(pixels):
            n = float(np.sum(pixels > 0))
            yy, xx = np.indices(pixels.shape)
            cy, cx = h / 2, w / 2
            d = np.where(pixels > 0, (yy - cy) ** 2 + (xx - cx) ** 2, 0.0)
            return np.array([n, -float(d.sum())])

        ga = GeneticAlgorithm(
            simulation_type='wing', grid_shape=(h, w),
            representation='pixel', population_size=15,
            mutation_rate=0.05, multi_objective=True, random_seed=7,
        )
        ga.optimize(fake_evaluator, max_generations=5)
        front = ga.get_pareto_front()
        assert len(front) >= 2
        # All members should be mutually non-dominated
        F = np.array([obj for _, obj in front])
        for i in range(len(F)):
            for j in range(len(F)):
                if i != j:
                    assert not mo.dominates(F[i], F[j])

        # History should record pareto_size and hypervolume
        record = ga.get_history()[-1]
        assert 'pareto_size' in record
        assert 'hypervolume_2d' in record


class TestSAMultiObjectiveSmokeTest:
    def test_synthetic_pareto_archive_grows(self):
        # Same maximize-all synthetic objectives as the GA smoke test:
        # f1 = pixel count, f2 = -sum of squared distances from center.
        h, w = 16, 32

        def fake_evaluator(pixels):
            n = float(np.sum(pixels > 0))
            yy, xx = np.indices(pixels.shape)
            cy, cx = h / 2, w / 2
            d = np.where(pixels > 0, (yy - cy) ** 2 + (xx - cx) ** 2, 0.0)
            return np.array([n, -float(d.sum())])

        sa = SimulatedAnnealing(
            simulation_type='wing', grid_shape=(h, w),
            representation='pixel', cooling_rate=0.95,
            multi_objective=True, random_seed=11,
        )
        sa.optimize(fake_evaluator, max_generations=80)
        front = sa.get_pareto_front()
        assert len(front) >= 2
        F = np.array([obj for _, obj in front])
        for i in range(len(F)):
            for j in range(len(F)):
                if i != j:
                    assert not mo.dominates(F[i], F[j])

        record = sa.get_history()[-1]
        assert 'pareto_size' in record
        assert 'hypervolume_2d' in record


class _StubWingOpt:
    """Minimal stand-in for WingOptimizer returning canned metrics, so the
    WingLiftDragEvaluator's branching (structural validity, the lift > 0 floor,
    drag negation) can be tested deterministically without an LBM solve. A real
    wing's near-zero lift is numerically noisy and grid-dependent, so the floor
    branch must not be exercised with a live simulation."""

    def __init__(self, metrics):
        self._metrics = metrics

    def evaluate(self, pixel_array):
        return 0.0  # scalar return is intentionally ignored by the evaluator

    def get_metrics(self):
        return self._metrics


class TestWingLiftDragEvaluator:
    """Contract for the wing (lift, -drag) Pareto evaluator.

    Drag is stored negated (maximize-all convention). Validity is read from the
    wrapped optimizer's metrics ('valid' False) plus a lift > 0 floor; both map
    to INVALID_OBJECTIVES so the axis-0 > 0 invariant (mo.is_invalid) holds for
    wings exactly as it does for bridges.
    """

    def test_valid_design_returns_lift_and_negated_drag(self):
        ev = mo.WingLiftDragEvaluator(_StubWingOpt(
            {'lift_force': 2.0, 'drag_force': 0.5}))
        obj = ev(np.ones((4, 4), dtype=int))
        assert obj.shape == (2,)
        assert obj[0] == 2.0          # lift, maximized as-is
        assert obj[1] == -0.5         # drag, negated for maximize-all
        assert not mo.is_invalid(obj)

    def test_structurally_invalid_returns_invalid(self):
        ev = mo.WingLiftDragEvaluator(_StubWingOpt(
            {'valid': False, 'reason': 'No material present'}))
        obj = ev(np.zeros((4, 4), dtype=int))
        assert mo.is_invalid(obj)
        assert np.all(np.isinf(obj))

    def test_zero_lift_is_invalid(self):
        # A wing that generates no lift carries no information for a
        # lift-maximizing front, so it is excluded (like a zero-load bridge).
        ev = mo.WingLiftDragEvaluator(_StubWingOpt(
            {'lift_force': 0.0, 'drag_force': 0.4}))
        assert mo.is_invalid(ev(np.ones((4, 4), dtype=int)))

    def test_negative_lift_is_invalid(self):
        # Downforce designs are excluded too, keeping the axis-0 > 0 invariant.
        ev = mo.WingLiftDragEvaluator(_StubWingOpt(
            {'lift_force': -0.3, 'drag_force': 0.4}))
        assert mo.is_invalid(ev(np.ones((4, 4), dtype=int)))

    def test_real_wing_integration(self):
        # End-to-end with a live LBM solve: an angled plate generates positive
        # lift, so the evaluator returns a valid [lift, -drag] vector that
        # matches the WingOptimizer's own metrics. (Config matches TestFlatPlate,
        # which is validated to produce positive lift at this angle.)
        from simulations.wing_optimizer import WingOptimizer
        nx, ny = 150, 60
        chord, angle = 30, 8.0
        opt = WingOptimizer(grid_width=nx, grid_height=ny,
                            reynolds_number=100, max_iterations=4000)
        cx, cy = nx // 4, ny // 2
        plate = np.zeros((ny, nx), dtype=int)
        a = np.radians(angle)
        for i in range(chord):
            x = cx + i
            y = cy - int(i * np.tan(a))
            if 0 <= x < nx and 1 <= y < ny - 1:
                plate[y - 1:y + 1, x] = 1

        ev = mo.WingLiftDragEvaluator(opt)
        obj = ev(plate)
        m = opt.get_metrics()
        assert m['lift_force'] > 0, "angled plate should generate positive lift"
        assert not mo.is_invalid(obj)
        assert abs(obj[0] - m['lift_force']) < 1e-9    # axis 0 == lift
        assert abs(obj[1] + m['drag_force']) < 1e-9    # axis 1 == -drag
