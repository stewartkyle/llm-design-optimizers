"""
Tests for Genetic Algorithm optimizer.

Following the physics-first testing philosophy, these tests focus on:
1. Basic functionality (GA runs without crashing)
2. Structural validity (restricted modes produce valid outputs)
3. Optimization behavior (fitness improves over generations)
"""

import numpy as np
import pytest
import sys
import os

# Add src/main to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from optimizers.genetic_algorithm import GeneticAlgorithm
from optimizers.utils import get_thickness_range
from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer


# Module-level evaluators -- must be picklable so they can be shipped to
# ProcessPoolExecutor workers in the parallel-reproducibility tests below.
def _pickle_safe_pixel_count(pixels):
    return float(np.sum(pixels > 0))


def _pickle_safe_pixel_count_mo(pixels):
    """Two-axis vector evaluator for multi-objective parallel tests."""
    n = float(np.sum(pixels > 0))
    return np.array([n, -n / 2.0], dtype=float)


class TestGABasicFunctionality:
    """Test that GA runs without crashing for all modes."""

    def test_bridge_parametric_runs(self):
        """GA with bridge parametric mode completes without error."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            max_lines=5,
            random_seed=42
        )

        # Simple evaluator that returns valid fitness for any design with material
        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = ga.optimize(simple_eval, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape
        assert fitness > 0

    def test_bridge_pixel_runs(self):
        """GA with bridge pixel mode completes without error."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='pixel',
            population_size=10,
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = ga.optimize(simple_eval, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape

    def test_wing_parametric_runs(self):
        """GA with wing parametric mode completes without error."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = ga.optimize(simple_eval, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape
        assert fitness > 0

    def test_wing_pixel_runs(self):
        """GA with wing pixel mode completes without error."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='pixel',
            population_size=10,
            random_seed=42
        )

        def simple_eval(pixels):
            material_count = np.sum(pixels > 0)
            return float(material_count) if material_count > 0 else float('-inf')

        solution, fitness = ga.optimize(simple_eval, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape


class TestRasterization:
    """Test that restricted representations produce valid rasterized outputs."""

    def test_bridge_lines_produce_material(self):
        """Bridge line rasterization produces non-empty pixel arrays."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        # Initialize population and check rasterization
        ga._initialize_population()

        for individual in ga.population:
            pixels = ga._individual_to_pixels(individual)
            assert pixels.shape == grid_shape
            assert np.sum(pixels > 0) > 0, "Line rasterization should produce material"

    def test_naca_produces_material(self):
        """NACA airfoil rasterization produces non-empty pixel arrays."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        ga._initialize_population()

        for individual in ga.population:
            pixels = ga._individual_to_pixels(individual)
            assert pixels.shape == grid_shape
            assert np.sum(pixels > 0) > 0, "NACA rasterization should produce material"

    def test_bridge_materials_valid(self):
        """Bridge line rasterization produces valid material values (0, 1, or 2)."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=5,
            random_seed=42
        )

        ga._initialize_population()

        for individual in ga.population:
            pixels = ga._individual_to_pixels(individual)
            unique_vals = set(np.unique(pixels))
            assert unique_vals.issubset({0, 1, 2}), f"Invalid material values: {unique_vals}"

    def test_wing_values_valid(self):
        """Wing NACA rasterization produces valid values (0 or 1)."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            random_seed=42
        )

        ga._initialize_population()

        for individual in ga.population:
            pixels = ga._individual_to_pixels(individual)
            unique_vals = set(np.unique(pixels))
            assert unique_vals.issubset({0, 1}), f"Invalid wing values: {unique_vals}"


class TestOptimizationBehavior:
    """Test that optimization improves fitness over generations."""

    def test_fitness_improves_or_maintains(self):
        """Best fitness should not decrease over generations."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=20,
            max_lines=5,
            random_seed=42
        )

        # Evaluator that rewards more material
        def eval_material_count(pixels):
            count = np.sum(pixels > 0)
            return float(count) if count > 0 else float('-inf')

        ga.optimize(eval_material_count, max_generations=10)

        history = ga.get_history()
        best_values = [h['best_fitness'] for h in history]

        # Best fitness should be monotonically non-decreasing
        for i in range(1, len(best_values)):
            assert best_values[i] >= best_values[i-1], \
                f"Fitness decreased from gen {i-1} to {i}: {best_values[i-1]} -> {best_values[i]}"

    def test_history_recorded(self):
        """Optimization records history correctly."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        ga.optimize(simple_eval, max_generations=5)

        history = ga.get_history()

        assert len(history) == 6  # gen 0 through 5
        assert all('generation' in h for h in history)
        assert all('best_fitness' in h for h in history)
        assert all('time_elapsed' in h for h in history)

    def test_valid_count_includes_negative_score_designs(self):
        """Regression: validity is the finite/-inf sentinel, not `fitness > 0`.
        A structurally valid design with a negative finite score (e.g. a wing
        with negative L/D) must count toward valid_count and mean_valid_fitness,
        not be miscounted as invalid. (The old `> 0` mask reported valid_count=0
        and mean_valid_fitness=0.0 here, hiding the whole population.)"""
        ga = GeneticAlgorithm(
            simulation_type='wing', grid_shape=(20, 40),
            representation='parametric', population_size=8, random_seed=1,
        )
        # NACA parametric designs are always structurally valid; score them all
        # at a finite negative value (a downforce-style L/D).
        ga.optimize(lambda pixels: -2.0, max_generations=3)

        last = ga.get_history()[-1]
        assert last['valid_count'] == 8, "valid negative-score designs miscounted as invalid"
        assert last['mean_valid_fitness'] == -2.0
        assert np.isfinite(last['best_fitness']) and last['best_fitness'] == -2.0


class TestReproducibility:
    """Test that random seed produces reproducible results."""

    def test_same_seed_same_results(self):
        """Same random seed should produce identical results."""
        grid_shape = (32, 64)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        # Run 1
        ga1 = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=123
        )
        solution1, fitness1 = ga1.optimize(simple_eval, max_generations=5)

        # Run 2 with same seed
        ga2 = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=123
        )
        solution2, fitness2 = ga2.optimize(simple_eval, max_generations=5)

        assert fitness1 == fitness2
        assert np.array_equal(solution1, solution2)

    def test_different_seed_different_results(self):
        """Different random seeds should typically produce different results."""
        grid_shape = (32, 64)

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        ga1 = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=123
        )
        solution1, _ = ga1.optimize(simple_eval, max_generations=5)

        ga2 = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=456
        )
        solution2, _ = ga2.optimize(simple_eval, max_generations=5)

        # Solutions should differ (not guaranteed but highly likely)
        assert not np.array_equal(solution1, solution2)


class TestIntegrationWithSimulations:
    """Integration tests with actual simulation evaluators."""

    def test_bridge_optimizer_integration(self):
        """GA works with BridgeOptimizer evaluator."""
        grid_shape = (32, 64)

        optimizer = BridgeOptimizer(
            grid_width=grid_shape[1],
            grid_height=grid_shape[0],
            max_material_fraction=0.5
        )

        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            max_lines=5,
            random_seed=42
        )

        solution, fitness = ga.optimize(optimizer.evaluate, max_generations=3)

        assert solution is not None
        assert solution.shape == grid_shape
        # Fitness may be -inf if design is invalid, but should complete

    def test_wing_optimizer_integration(self):
        """GA works with WingOptimizer evaluator."""
        grid_shape = (32, 64)

        optimizer = WingOptimizer(
            grid_width=grid_shape[1],
            grid_height=grid_shape[0],
            max_material_fraction=0.5
        )

        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=42
        )

        # Run for just a few generations (fluid sim is slower)
        solution, fitness = ga.optimize(optimizer.evaluate, max_generations=2)

        assert solution is not None
        assert solution.shape == grid_shape


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_all_invalid_run_returns_without_crashing(self):
        """Regression: a single-objective run where every design is structurally
        invalid (evaluator always returns the -inf sentinel) must return a
        valid-shaped solution with best_fitness == -inf, not crash on
        best_solution.copy(). This is the unrestricted pixel-baseline scenario
        (random wings are mostly invalid). Before the fix, `-inf > -inf` was
        False so best_solution stayed None and optimize() raised AttributeError."""
        grid_shape = (16, 32)
        ga = GeneticAlgorithm(
            simulation_type='wing', grid_shape=grid_shape,
            representation='pixel', population_size=6, random_seed=0,
        )
        solution, fitness = ga.optimize(lambda pixels: float('-inf'), max_generations=2)
        assert solution is not None
        assert solution.shape == grid_shape
        assert np.isneginf(fitness)

    def test_single_generation(self):
        """GA works with just one generation."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        solution, fitness = ga.optimize(simple_eval, max_generations=1)

        assert solution is not None
        assert len(ga.get_history()) == 2  # gen 0 and gen 1

    def test_small_population(self):
        """GA works with small population."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='wing',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=5,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        solution, fitness = ga.optimize(simple_eval, max_generations=3)

        assert solution is not None

    def test_reset_works(self):
        """Reset clears state properly."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            random_seed=42
        )

        def simple_eval(pixels):
            return float(np.sum(pixels > 0))

        ga.optimize(simple_eval, max_generations=3)

        assert ga.best_solution is not None
        assert len(ga.history) > 0

        ga.reset()

        assert ga.best_solution is None
        assert len(ga.history) == 0
        assert ga.best_fitness == float('-inf')

    def test_tournament_size_exceeds_population_raises(self):
        """Constructor rejects tournament_size > population_size."""
        with pytest.raises(ValueError, match="tournament_size"):
            GeneticAlgorithm(
                simulation_type='bridge',
                grid_shape=(32, 64),
                representation='parametric',
                population_size=10,
                tournament_size=20,
                random_seed=42
            )

    def test_bridge_material_mutation_occurs(self):
        """Material mutation pathway is reachable in bridge parametric mode."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            mutation_rate=1.0,
            random_seed=42
        )

        # Create a line with material 1 and mutate many times
        original_line = {
            'x1': 0.2, 'y1': 0.5, 'x2': 0.8, 'y2': 0.5,
            'thickness': 3, 'material': 1
        }

        material_changed = False
        for seed in range(200):
            ga.rng = np.random.default_rng(seed)
            result = ga._mutate_bridge_lines([original_line.copy()])
            if result[0]['material'] != original_line['material']:
                material_changed = True
                break

        assert material_changed, "Material mutation never occurred across 200 seeds"

    def test_bridge_mutation_preserves_spanning_line(self):
        """The spanning deck line lives at index 0 by convention; mutation
        must never pop it (this would disconnect the bridge from the abutments).
        Pre-fix, _mutate_bridge_lines could remove any line including index 0."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            population_size=10,
            mutation_rate=1.0,
            random_seed=42,
        )

        # Use a sentinel key (line.copy() is a shallow dict copy so unknown
        # keys propagate). Remove operations would re-index a different line
        # to position 0, which would not carry the sentinel.
        for seed in range(300):
            ga.rng = np.random.default_rng(seed)
            individual = [{
                'x1': 0.0, 'y1': 0.16, 'x2': 1.0, 'y2': 0.16,
                'thickness': 3, 'material': 1, '_spanning_sentinel': True,
            }]
            for _ in range(4):  # 5 lines total
                individual.append({
                    'x1': 0.2, 'y1': 0.3, 'x2': 0.7, 'y2': 0.4,
                    'thickness': 2, 'material': 1
                })
            mutated = ga._mutate_bridge_lines(individual)
            assert len(mutated) >= 1, "Mutation produced empty individual"
            assert mutated[0].get('_spanning_sentinel') is True, (
                f"Seed {seed}: spanning line at index 0 was removed "
                f"(index 0 now has keys {list(mutated[0].keys())})")

    def test_bridge_crossover_preserves_spanning_line(self):
        """Crossover must put a spanning line at child index 0. Pre-fix,
        _crossover_bridge_lines concatenated parents and (when truncating)
        could place any line at index 0 -- including a non-spanning support."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            max_lines=4,
            random_seed=42,
        )

        def make_parent(tag):
            head = {
                'x1': 0.0, 'y1': 0.16, 'x2': 1.0, 'y2': 0.16,
                'thickness': 3, 'material': 1, '_spanning_tag': tag,
            }
            tails = [
                {'x1': 0.2, 'y1': 0.3, 'x2': 0.7, 'y2': 0.4,
                 'thickness': 2, 'material': 1}
                for _ in range(5)  # 6 lines total -> truncation forced (max_lines=4)
            ]
            return [head] + tails

        for seed in range(200):
            ga.rng = np.random.default_rng(seed)
            p1 = make_parent('p1')
            p2 = make_parent('p2')
            child = ga._crossover_bridge_lines(p1, p2)
            assert len(child) <= ga.max_lines, "Child exceeds max_lines"
            assert child[0].get('_spanning_tag') in ('p1', 'p2'), (
                f"Seed {seed}: child index 0 is not a spanning line "
                f"(keys={list(child[0].keys())})")

    def test_bridge_mutation_preserves_spanning_endpoints(self):
        """Mutation must keep the spanning line's x1=0 and x2=1 so it stays
        anchored to both abutments. Pre-fix, mutation_type 0 or 2 could
        perturb either endpoint of any line, including index 0."""
        grid_shape = (32, 64)
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=grid_shape,
            representation='parametric',
            mutation_rate=1.0,
            random_seed=42,
        )

        for seed in range(300):
            ga.rng = np.random.default_rng(seed)
            individual = [{
                'x1': 0.0, 'y1': 0.16, 'x2': 1.0, 'y2': 0.16,
                'thickness': 3, 'material': 1,
            }]
            for _ in range(4):
                individual.append({
                    'x1': 0.2, 'y1': 0.3, 'x2': 0.7, 'y2': 0.4,
                    'thickness': 2, 'material': 1
                })
            mutated = ga._mutate_bridge_lines(individual)
            assert mutated[0]['x1'] == 0.0, (
                f"Seed {seed}: spanning line x1 perturbed to {mutated[0]['x1']}")
            assert mutated[0]['x2'] == 1.0, (
                f"Seed {seed}: spanning line x2 perturbed to {mutated[0]['x2']}")
            assert mutated[0]['y1'] == 0.16, (
                f"Seed {seed}: spanning line y1 perturbed to {mutated[0]['y1']}")
            assert mutated[0]['y2'] == 0.16, (
                f"Seed {seed}: spanning line y2 perturbed to {mutated[0]['y2']}")


class TestThicknessScaling:
    """Test that bridge parametric thickness scales with grid resolution."""

    def test_thickness_range_baseline_64(self):
        """At 128x64 (min=64) the historical range is preserved."""
        tr = get_thickness_range((64, 128))
        assert tr['support_min'] == 1
        assert tr['support_max'] == 3
        assert tr['spanning_min'] == 3
        assert tr['spanning_max'] == 4
        assert tr['mutation_step'] == 1
        assert tr['mutation_clip_max'] == 5

    def test_thickness_range_scales_with_grid(self):
        """Thickness ranges roughly double at each doubling of min(h, w)."""
        tr_small = get_thickness_range((64, 128))
        tr_med = get_thickness_range((128, 256))
        tr_large = get_thickness_range((256, 512))

        assert tr_med['spanning_max'] > tr_small['spanning_max']
        assert tr_large['spanning_max'] > tr_med['spanning_max']
        assert tr_med['mutation_step'] >= tr_small['mutation_step']
        assert tr_large['mutation_clip_max'] > tr_med['mutation_clip_max']

    def test_thickness_overrides_apply(self):
        """Overrides take precedence over auto-scaled defaults."""
        tr = get_thickness_range((128, 256), overrides={'spanning_max': 99})
        assert tr['spanning_max'] == 99
        # Other keys still auto-scaled
        assert tr['support_min'] == 2

    def test_ga_uses_scaled_thickness_at_medium_grid(self):
        """At 256x128 the GA generates lines with scaled thickness."""
        grid_shape = (128, 256)
        ga = GeneticAlgorithm(
            simulation_type='bridge', grid_shape=grid_shape,
            representation='parametric', population_size=20, random_seed=7
        )
        # Compare against the historical (128x64) baseline so a bug that
        # pinned thickness at the unscaled 3-4 / 1-3 ranges would fail here.
        ga_baseline = GeneticAlgorithm(
            simulation_type='bridge', grid_shape=(64, 128),
            representation='parametric', population_size=20, random_seed=7
        )

        # Spanning line is index 0, support lines follow
        observed_spanning = []
        observed_support = []
        baseline_spanning = []
        baseline_support = []
        for _ in range(50):
            lines = ga._random_bridge_lines()
            observed_spanning.append(lines[0]['thickness'])
            for line in lines[1:]:
                observed_support.append(line['thickness'])
            baseline_lines = ga_baseline._random_bridge_lines()
            baseline_spanning.append(baseline_lines[0]['thickness'])
            for line in baseline_lines[1:]:
                baseline_support.append(line['thickness'])

        # At base=2.0: spanning in [6, 8], support in [2, 6]. Verify both
        # bounds, not just the floor (which would be true even unscaled).
        tr = ga.thickness_range
        assert min(observed_spanning) >= tr['spanning_min']
        assert max(observed_spanning) <= tr['spanning_max']
        assert min(observed_support) >= tr['support_min']
        assert max(observed_support) <= tr['support_max']

        # And the scaled GA must reach values the unscaled baseline cannot
        # (baseline spanning maxes at 4, support at 3).
        assert max(observed_spanning) > max(baseline_spanning)
        assert max(observed_support) > max(baseline_support)

    def test_bridge_pixel_count_scales_with_grid(self):
        """Rasterized spanning line is meaningfully thicker at 256x128 than 128x64."""
        grid_small = (64, 128)
        grid_med = (128, 256)
        ga_small = GeneticAlgorithm(simulation_type='bridge', grid_shape=grid_small,
                                    representation='parametric', population_size=10, random_seed=3)
        ga_med = GeneticAlgorithm(simulation_type='bridge', grid_shape=grid_med,
                                  representation='parametric', population_size=10, random_seed=3)

        # Generate a population and rasterize each individual; pixel counts should
        # scale roughly with grid area (4x) but the per-line thickness scaling
        # ensures the structures are not comparatively thinner.
        ga_small._initialize_population()
        ga_med._initialize_population()

        avg_small = np.mean([np.sum(ga_small._individual_to_pixels(ind) > 0)
                             for ind in ga_small.population])
        avg_med = np.mean([np.sum(ga_med._individual_to_pixels(ind) > 0)
                           for ind in ga_med.population])

        # Pixel count at 256x128 should be more than 2x the 128x64 baseline
        # (proves thickness scaling actually scaled, not just stayed constant)
        assert avg_med > 2 * avg_small, \
            f"Material count did not scale: small={avg_small:.0f}, med={avg_med:.0f}"


class TestParallelEvaluation:
    """Verify that n_workers > 1 produces bit-for-bit identical runs to the
    serial path for the same random_seed.

    This is the methodological backbone of the parallel-GA design: workers
    only evaluate the (deterministic, pure) evaluator; selection / crossover
    / mutation stay on the main process and consume `self.rng` in unchanged
    order. If this test ever fails, the parallel implementation has leaked
    randomness or reordered deterministic state and the wall-clock speedup
    is no longer free of side effects on the published convergence curves.
    """

    def _run(self, n_workers, seed=42, gens=4):
        ga = GeneticAlgorithm(
            simulation_type='bridge',
            grid_shape=(32, 64),
            representation='parametric',
            population_size=8,
            random_seed=seed,
            n_workers=n_workers,
        )
        solution, fitness = ga.optimize(_pickle_safe_pixel_count, max_generations=gens)
        return solution, fitness, ga.get_history()

    def test_parallel_matches_serial_single_objective(self):
        sol_serial, fit_serial, hist_serial = self._run(n_workers=None)
        sol_parallel, fit_parallel, hist_parallel = self._run(n_workers=2)

        assert fit_serial == fit_parallel
        assert np.array_equal(sol_serial, sol_parallel)
        assert len(hist_serial) == len(hist_parallel)
        for s, p in zip(hist_serial, hist_parallel):
            assert s['generation'] == p['generation']
            assert s['best_fitness'] == p['best_fitness']
            assert s['mean_fitness'] == p['mean_fitness']
            assert s['valid_count'] == p['valid_count']

    def test_parallel_matches_serial_multi_objective(self):
        def _run_mo(n_workers):
            ga = GeneticAlgorithm(
                simulation_type='bridge',
                grid_shape=(32, 64),
                representation='parametric',
                population_size=8,
                random_seed=7,
                multi_objective=True,
                n_workers=n_workers,
            )
            ga.optimize(_pickle_safe_pixel_count_mo, max_generations=3)
            return ga.get_history(), ga.pareto_front

        hist_serial, front_serial = _run_mo(None)
        hist_parallel, front_parallel = _run_mo(2)

        assert len(hist_serial) == len(hist_parallel)
        for s, p in zip(hist_serial, hist_parallel):
            assert s['pareto_size'] == p['pareto_size']
            assert s['hypervolume_2d'] == p['hypervolume_2d']
        assert len(front_serial) == len(front_parallel)
        for (s_sol, s_obj), (p_sol, p_obj) in zip(front_serial, front_parallel):
            assert np.array_equal(s_sol, p_sol)
            assert np.array_equal(s_obj, p_obj)
