"""
Tests for the random-search control (best-of-N draws from the parametric
initializer shared by the GA and SA).
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from optimizers import RandomSearch, SimulatedAnnealing


def _count_pixels(pixels):
    """A cheap deterministic stand-in for a physics evaluator."""
    return float(np.count_nonzero(pixels))


class TestRandomSearch:

    def test_spends_exactly_the_budget_and_keeps_the_best(self):
        calls = []

        def evaluator(pixels):
            f = _count_pixels(pixels)
            calls.append(f)
            return f

        rs = RandomSearch('bridge', (64, 128), random_seed=3)
        best, fitness = rs.optimize(evaluator, max_generations=25)
        assert len(calls) == 25
        assert fitness == max(calls)
        assert _count_pixels(best) == fitness
        history = rs.get_history()
        assert len(history) == 25
        assert history[-1]['best_fitness'] == fitness
        # best-so-far never decreases
        bests = [h['best_fitness'] for h in history]
        assert all(b2 >= b1 for b1, b2 in zip(bests, bests[1:]))

    def test_same_seed_same_results(self):
        a = RandomSearch('wing', (64, 128), random_seed=11)
        b = RandomSearch('wing', (64, 128), random_seed=11)
        sa, fa = a.optimize(_count_pixels, max_generations=10)
        sb, fb = b.optimize(_count_pixels, max_generations=10)
        assert fa == fb
        assert np.array_equal(sa, sb)

    def test_first_draw_matches_the_annealer_initializer(self):
        """Seed k of the control opens with the same design as seed k of SA."""
        for sim in ('bridge', 'wing'):
            rs = RandomSearch(sim, (64, 128), random_seed=7)
            sa = SimulatedAnnealing(sim, (64, 128), representation='parametric', random_seed=7)
            first = rs._sampler._individual_to_pixels(rs._sampler._random_individual())
            expected = sa._individual_to_pixels(sa._random_individual())
            assert np.array_equal(first, expected)

    def test_infeasible_draws_leave_no_best(self):
        rs = RandomSearch('bridge', (64, 128), random_seed=0)
        best, fitness = rs.optimize(lambda pixels: float('-inf'), max_generations=5)
        assert best is None
        assert fitness == float('-inf')
