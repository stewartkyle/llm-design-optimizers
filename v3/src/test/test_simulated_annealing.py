"""
Tests for Simulated Annealing optimizer.

Following the physics-first testing philosophy, these tests focus on:
1. Basic functionality (SA runs without crashing)
2. Neighbor generation validity
3. Optimization behavior (temperature cools, best fitness monotonic)
4. Reproducibility with random seeds
5. Integration with simulation evaluators
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from optimizers.simulated_annealing import SimulatedAnnealing
from optimizers.multi_objective import INVALID_OBJECTIVES, is_invalid
from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer


class TestSABasicFunctionality:
    """Test that SA runs without crashing for all modes."""

    def test_bridge_parametric_runs(self):
        """SA with bridge parametric mode completes without error."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = sa.optimize(simple_eval, max_generations=20)

        assert solution is not None
        assert solution.shape == grid_shape
        assert fitness > 0

    def test_bridge_pixel_runs(self):
        """SA with bridge pixel mode completes without error."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='pixel',
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = sa.optimize(simple_eval, max_generations=20)

        assert solution is not None
        assert solution.shape == grid_shape

    def test_wing_parametric_runs(self):
        """SA with wing parametric mode completes without error."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = sa.optimize(simple_eval, max_generations=20)

        assert solution is not None
        assert solution.shape == grid_shape
        assert fitness > 0

    def test_wing_pixel_runs(self):
        """SA with wing pixel mode completes without error."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='pixel',
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = sa.optimize(simple_eval, max_generations=20)

        assert solution is not None
        assert solution.shape == grid_shape


class TestNeighborGeneration:
    """Test that neighbor generation produces valid, different solutions."""

    def test_pixel_neighbor_differs(self):
        """Pixel neighbor should differ from current solution."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='pixel',
            initial_temperature=10.0,
            random_seed=42
        )

        sa.current_solution = sa._random_pixel_individual()

        neighbor = sa._generate_neighbor()
        assert not np.array_equal(neighbor, sa.current_solution)

    def test_parametric_bridge_neighbor_valid(self):
        """Perturbed bridge lines should still produce material."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=10.0,
            max_lines=5,
            random_seed=42
        )

        sa.current_solution = sa._random_bridge_lines()

        for _ in range(10):
            neighbor = sa._generate_neighbor()
            pixels = sa._individual_to_pixels(neighbor)
            assert pixels.shape == grid_shape
            assert np.sum(pixels > 0) > 0

    def test_parametric_wing_neighbor_valid(self):
        """Perturbed NACA params should still produce material."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=10.0,
            random_seed=42
        )

        sa.current_solution = sa._random_naca_params()

        for _ in range(10):
            neighbor = sa._generate_neighbor()
            pixels = sa._individual_to_pixels(neighbor)
            assert pixels.shape == grid_shape
            assert np.sum(pixels > 0) > 0

    def test_bridge_neighbor_preserves_spanning_endpoints(self):
        """Neighbor generation must keep the spanning line's x1=0 and x2=1 so
        it stays anchored to both abutments. Pre-fix, perturbations of
        param_choice 0 or 2 -- and the no-add/no-remove fallback -- could
        shift the spanning line's endpoints away from the abutments."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=10.0,
            max_lines=5,
            random_seed=42,
        )

        def make_solution(n_lines):
            sol = [{
                'x1': 0.0, 'y1': 0.16, 'x2': 1.0, 'y2': 0.16,
                'thickness': 3, 'material': 1,
            }]
            for _ in range(n_lines - 1):
                sol.append({
                    'x1': 0.2, 'y1': 0.3, 'x2': 0.7, 'y2': 0.4,
                    'thickness': 2, 'material': 1,
                })
            return sol

        # n_lines=5 exercises the perturb + remove paths; n_lines=1 forces
        # the fallback branch (len<=1, can't add at max_lines, can't remove).
        for n_lines in (5, 1):
            for seed in range(200):
                sa.rng = np.random.default_rng(seed)
                sa.current_solution = make_solution(n_lines)
                # Force max_lines == len so the add path is unreachable
                # in the n_lines=1 case to exercise the fallback.
                sa.max_lines = n_lines
                neighbor = sa._neighbor_bridge_lines()
                assert neighbor[0]['x1'] == 0.0, (
                    f"n_lines={n_lines} seed={seed}: x1 perturbed to {neighbor[0]['x1']}")
                assert neighbor[0]['x2'] == 1.0, (
                    f"n_lines={n_lines} seed={seed}: x2 perturbed to {neighbor[0]['x2']}")
                assert neighbor[0]['y1'] == 0.16, (
                    f"n_lines={n_lines} seed={seed}: y1 perturbed to {neighbor[0]['y1']}")
                assert neighbor[0]['y2'] == 0.16, (
                    f"n_lines={n_lines} seed={seed}: y2 perturbed to {neighbor[0]['y2']}")

    def test_bridge_neighbor_can_grow_from_single_line(self):
        """When the current solution is just the spanning line (len=1), the
        add path must still be reachable so SA can grow multi-line designs.
        Pre-fix, the conditional `r < 0.7 or (len <= 1 and r < 0.85)` routed
        the [0.7, 0.85) range to perturb at len<=1, blocking adds and
        trapping SA at the spanning line once removals shrank it there."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=10.0,
            max_lines=10,
            random_seed=42,
        )

        # Start from just the spanning line.
        sa.current_solution = [{
            'x1': 0.0, 'y1': 0.16, 'x2': 1.0, 'y2': 0.16,
            'thickness': 3, 'material': 1,
        }]

        n_grew = 0
        n_trials = 1000
        for seed in range(n_trials):
            sa.rng = np.random.default_rng(seed)
            neighbor = sa._neighbor_bridge_lines()
            if len(neighbor) == 2:
                n_grew += 1

        # Add path is taken with probability ~0.15 per call; over 1000 trials
        # we expect ~150 grows. Allow a wide tolerance for RNG variance.
        assert n_grew > 50, (
            f"SA never grows from len=1 frequently enough: {n_grew}/{n_trials} "
            f"trials added a line (expected ~150). The add path is unreachable.")


class TestRasterization:
    """Test that restricted representations produce valid rasterized outputs."""

    def test_bridge_materials_valid(self):
        """Bridge parametric rasterization produces valid material values (0, 1, or 2)."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        for _ in range(10):
            individual = sa._random_bridge_lines()
            pixels = sa._individual_to_pixels(individual)
            unique_vals = set(np.unique(pixels))
            assert unique_vals.issubset({0, 1, 2}), f"Invalid material values: {unique_vals}"

    def test_wing_values_valid(self):
        """Wing parametric rasterization produces valid values (0 or 1)."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        for _ in range(10):
            individual = sa._random_naca_params()
            pixels = sa._individual_to_pixels(individual)
            unique_vals = set(np.unique(pixels))
            assert unique_vals.issubset({0, 1}), f"Invalid wing values: {unique_vals}"


class TestOptimizationBehavior:
    """Test core SA optimization properties."""

    def test_best_fitness_never_decreases(self):
        """Best fitness should be monotonically non-decreasing."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        def eval_material_count(pixels):
            count = np.sum(pixels > 0)
            return float(count) if count > 0 else float('-inf')

        sa.optimize(eval_material_count, max_generations=50)

        history = sa.get_history()
        best_values = [h['best_fitness'] for h in history]

        for i in range(1, len(best_values)):
            assert best_values[i] >= best_values[i-1], \
                f"Best fitness decreased from iter {i-1} to {i}: {best_values[i-1]} -> {best_values[i]}"

    def test_valid_design_below_minus_one_is_not_rejected(self):
        """Regression: a structurally valid design with a finite score below -1.0
        -- e.g. a wing producing downforce, whose L/D is negative -- must be
        accepted as feasible, not mistaken for the invalid sentinel. (The old
        `fitness > -1.0` gate wrongly rejected these; the gate now tests
        np.isfinite.) This exercises only the acceptance side; the parametric
        evaluator never returns the -inf sentinel, so the rejection branch is
        covered separately by the integration tests."""
        sa = SimulatedAnnealing(
            simulation_type='wing', grid_shape=(20, 40),
            representation='parametric', random_seed=0,
        )

        # Structurally invalid (empty) -> -inf; any valid design -> a finite
        # negative score well below -1.0.
        def eval_negative(pixels):
            return float('-inf') if np.sum(pixels > 0) == 0 else -5.0

        _, best = sa.optimize(eval_negative, max_generations=15)
        assert np.isfinite(best), "valid sub--1.0 design wrongly rejected as infeasible"
        assert best == -5.0

    def test_temperature_decreases(self):
        """Temperature should generally decrease over iterations."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=100.0,
            cooling_rate=0.95,
            reheat_patience=1000,  # Disable reheating for this test
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        sa.optimize(simple_eval, max_generations=30)

        history = sa.get_history()
        temps = [h['temperature'] for h in history]

        # Temperature at end should be much lower than at start
        assert temps[-1] < temps[0] * 0.5

    def test_history_recorded(self):
        """Optimization records history with expected fields."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        sa.optimize(simple_eval, max_generations=10)

        history = sa.get_history()
        assert len(history) > 0

        for h in history:
            assert 'generation' in h
            assert 'best_fitness' in h
            assert 'current_fitness' in h
            assert 'temperature' in h
            assert 'accepted' in h
            assert 'time_elapsed' in h


    def test_reheating_occurs(self):
        """Temperature should reheat after patience iterations without improvement."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=100.0,
            cooling_rate=0.8,
            reheat_patience=5,
            random_seed=42
        )

        # Constant fitness means no improvement ever happens
        def constant_eval(pixels):
            return 1.0

        sa.optimize(constant_eval, max_generations=20)

        history = sa.get_history()
        temps = [h['temperature'] for h in history]

        # After aggressive cooling (0.8) for 5 iterations, T drops to ~32.8.
        # Reheat sets T = 100 * 0.5 = 50.0, which is higher than the cooled value.
        found_reheat = False
        for i in range(1, len(temps)):
            if temps[i] > temps[i-1]:
                found_reheat = True
                break

        assert found_reheat, "Temperature never increased - reheating did not occur"

    def test_convergence_threshold_stops_early(self):
        """SA should stop early when convergence threshold is reached."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        # Parametric bridge rasterizes to many material pixels, so the
        # initial fitness already exceeds threshold=1.0. Convergence is
        # checked after each iteration's history record, so we expect
        # exactly the iter-0 setup record plus the iter-1 record.
        solution, fitness = sa.optimize(
            simple_eval, max_generations=200, convergence_threshold=1.0
        )

        history = sa.get_history()
        assert len(history) == 2, \
            f"Expected stop after 1 iteration, ran {len(history) - 1}"
        assert fitness >= 1.0


class TestReproducibility:
    """Test that random seed produces reproducible results."""

    def test_same_seed_same_results(self):
        """Same random seed should produce identical results."""
        grid_shape = (32, 64)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        sa1 = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=123
        )
        solution1, fitness1 = sa1.optimize(simple_eval, max_generations=20)

        sa2 = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=123
        )
        solution2, fitness2 = sa2.optimize(simple_eval, max_generations=20)

        assert fitness1 == fitness2
        assert np.array_equal(solution1, solution2)

    def test_different_seed_different_results(self):
        """Different random seeds should typically produce different results."""
        grid_shape = (32, 64)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        sa1 = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=123
        )
        solution1, _ = sa1.optimize(simple_eval, max_generations=20)

        sa2 = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=456
        )
        solution2, _ = sa2.optimize(simple_eval, max_generations=20)

        assert not np.array_equal(solution1, solution2)


class TestIntegrationWithSimulations:
    """Integration tests with actual simulation evaluators."""

    def test_bridge_optimizer_integration(self):
        """SA works with BridgeOptimizer evaluator."""
        grid_shape = (32, 64)

        optimizer = BridgeOptimizer(
            grid_width=grid_shape[1],
            grid_height=grid_shape[0],
            max_material_fraction=0.5
        )

        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        solution, fitness = sa.optimize(optimizer.evaluate, max_generations=10)

        assert solution is not None
        assert solution.shape == grid_shape

    def test_wing_optimizer_integration(self):
        """SA works with WingOptimizer evaluator."""
        grid_shape = (32, 64)

        optimizer = WingOptimizer(
            grid_width=grid_shape[1],
            grid_height=grid_shape[0],
            max_material_fraction=0.5
        )

        sa = SimulatedAnnealing(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        solution, fitness = sa.optimize(optimizer.evaluate, max_generations=5)

        assert solution is not None
        assert solution.shape == grid_shape


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_single_iteration(self):
        """SA works with just one iteration."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        solution, fitness = sa.optimize(simple_eval, max_generations=1)

        assert solution is not None
        assert len(sa.get_history()) == 2  # iteration 0 and 1

    def test_reset_works(self):
        """Reset clears state properly."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=100.0,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        sa.optimize(simple_eval, max_generations=10)

        assert sa.best_solution is not None
        assert len(sa.history) > 0

        sa.reset()

        assert sa.best_solution is None
        assert len(sa.history) == 0
        assert sa.best_fitness == float('-inf')
        assert sa.temperature == 100.0
        assert sa.current_solution is None
        assert sa.current_fitness == float('-inf')
        assert sa.current_objectives is None

    def test_min_temperature_stops_optimization(self):
        """SA should stop when temperature drops below min_temperature."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=10.0,
            cooling_rate=0.5,
            min_temperature=1.0,
            reheat_patience=10000,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        max_gens = 100
        sa.optimize(simple_eval, max_generations=max_gens)

        history = sa.get_history()
        # With cooling_rate=0.5: T goes 10 -> 5 -> 2.5 -> 1.25 -> 0.625 (< 1.0, stops)
        assert len(history) < max_gens + 1, \
            f"Expected early stop but ran all {max_gens} generations"
        assert sa.temperature < 1.0, (
            f"Expected temperature to drop below min_temperature=1.0, got {sa.temperature}"
        )

    def test_invalid_representation_raises(self):
        """Constructor rejects invalid representation."""
        with pytest.raises(ValueError, match="representation"):
            SimulatedAnnealing(
                simulation_type='bridge',
                grid_shape=(32, 64),
                representation='invalid',
                random_seed=42
            )

    def test_auto_temperature_scaling(self):
        """Auto-scaled temperature should be a positive, reasonable value."""
        grid_shape = (32, 64)
        sa = SimulatedAnnealing(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            initial_temperature=None,
            random_seed=42
        )

        def simple_eval(pixels):
            count = np.sum(pixels > 0)
            return float(count) if count > 0 else float('-inf')

        sa.optimize(simple_eval, max_generations=10)

        assert sa.initial_temperature is not None
        assert sa.initial_temperature > 0
        assert sa.initial_temperature < 1e10  # Sanity upper bound

    def test_multi_objective_all_infeasible_start_does_not_crash(self):
        """Multi-objective pixel search with no feasible start must run, not crash.

        Regression: pixel bridges are almost always infeasible, so the initial
        feasible-point search leaves current_objectives at the [-inf, -inf]
        sentinel. Auto-scaling then took norm([-inf, -inf]) = inf as the initial
        temperature, and the temperature ratio inf/inf = NaN crashed the pixel
        neighbor's flip-count (`int(NaN)`). The run must instead complete the full
        budget with a finite temperature and an empty archive -- the honest
        "unrestricted pixel search fails" datum, consistent with GA-pixel."""
        sa = SimulatedAnnealing(
            simulation_type='bridge', grid_shape=(32, 64),
            representation='pixel', min_temperature=0.0,
            multi_objective=True, random_seed=7,
        )

        def always_invalid(pixels):
            return INVALID_OBJECTIVES.copy()

        # Must not raise (pre-fix: ValueError "cannot convert float NaN to integer").
        sa.optimize(always_invalid, max_generations=50)

        assert np.isfinite(sa.initial_temperature), \
            f"initial_temperature must be finite, got {sa.initial_temperature}"
        assert sa.get_pareto_front() == [], "no feasible design should have entered the archive"
        assert len(sa.get_history()) == 51  # iteration 0 plus 50 iterations, full budget


class TestMultiObjectiveReheat:
    """Verify that multi-objective reheat keeps current_solution and
    current_objectives synchronized. Pre-fix, reheat updated only
    current_objectives, so subsequent Metropolis comparisons used a stale
    baseline (the OLD solution's neighbourhood with the NEW objectives)."""

    @staticmethod
    def _synthetic_evaluator(pixels):
        n = float(np.sum(pixels > 0))
        if n == 0:
            return INVALID_OBJECTIVES.copy()
        # Two competing objectives based on count and squared distance from grid center.
        yy, xx = np.indices(pixels.shape)
        cy, cx = pixels.shape[0] / 2, pixels.shape[1] / 2
        d = np.where(pixels > 0, (yy - cy) ** 2 + (xx - cx) ** 2, 0.0)
        return np.array([n, -float(d.sum())])

    def test_pixel_mode_reheat_keeps_pair_consistent(self):
        """In pixel mode the archive can re-seed current_solution directly.
        After many reheats, evaluator(current_solution) must equal current_objectives."""
        h, w = 16, 32
        sa = SimulatedAnnealing(
            simulation_type='wing', grid_shape=(h, w),
            representation='pixel', cooling_rate=0.99,
            reheat_patience=2, multi_objective=True,
            random_seed=42,
        )
        sa.optimize(self._synthetic_evaluator, max_generations=30)

        assert sa.current_solution is not None
        assert sa.current_objectives is not None

        if is_invalid(sa.current_objectives):
            pytest.skip("SA never produced a valid design; nothing to check.")
        recomputed = self._synthetic_evaluator(sa.current_solution)
        assert np.allclose(recomputed, sa.current_objectives, atol=1e-9), (
            f"current_solution and current_objectives disagree after reheat: "
            f"recomputed={recomputed}, stored={sa.current_objectives}")

    def test_parametric_mode_reheat_keeps_pair_consistent(self):
        """The archive only stores rasterized pixels, so parametric mode cannot
        be re-seeded from it. The fix skips the re-seed entirely; verify that
        current_solution and current_objectives still rasterize to the same
        objectives at the end of a run with frequent reheats."""
        h, w = 16, 32
        sa = SimulatedAnnealing(
            simulation_type='bridge', grid_shape=(h, w),
            representation='parametric', cooling_rate=0.99,
            reheat_patience=2, multi_objective=True,
            random_seed=11,
        )
        sa.optimize(self._synthetic_evaluator, max_generations=30)

        assert sa.current_solution is not None
        assert sa.current_objectives is not None

        if is_invalid(sa.current_objectives):
            pytest.skip("SA never produced a valid design; nothing to check.")
        pixels = sa._individual_to_pixels(sa.current_solution)
        recomputed = self._synthetic_evaluator(pixels)
        assert np.allclose(recomputed, sa.current_objectives, atol=1e-9), (
            f"Parametric current_solution and current_objectives disagree: "
            f"recomputed={recomputed}, stored={sa.current_objectives}")
