"""
Random-search control for the parametric encodings.

Draws independent candidates from the initial-design distribution that the
genetic algorithm and simulated annealing share (their initializers are
identical) and keeps the best one. Run at the same budget, evaluator, and seeds
as the metaheuristics, the gap between this control and them is the value the
search adds over the encoding itself.
"""

import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from .base_optimizer import BaseOptimizer
from .simulated_annealing import SimulatedAnnealing


class RandomSearch(BaseOptimizer):
    """Best-of-N random sampling in a design representation.

    Every iteration draws one fresh individual with the annealer's initializer
    (the same code as the genetic algorithm's, grid-aware thickness ranges
    included), rasterizes it, and evaluates it. Nothing is perturbed or
    inherited between iterations, so N iterations cost exactly N evaluations.
    Single-objective only.
    """

    def __init__(self, simulation_type: str, grid_shape: Tuple[int, int],
                 representation: str = 'parametric',
                 thickness_overrides: Optional[Dict[str, int]] = None,
                 random_seed: Optional[int] = None):
        super().__init__(simulation_type, grid_shape, random_seed)
        self.representation = representation
        # The annealer serves only as the source of random individuals and their
        # rasterization. Seeded identically, seed k of the control opens with the
        # same draw as seed k of the annealer.
        self._sampler = SimulatedAnnealing(simulation_type, grid_shape,
                                           representation=representation,
                                           thickness_overrides=thickness_overrides,
                                           random_seed=random_seed)

    def optimize(self, evaluator: Callable[[np.ndarray], Any],
                 max_generations: int,
                 convergence_threshold: Optional[float] = None) -> Tuple[np.ndarray, float]:
        start = time.time()
        for i in range(max_generations):
            pixels = self._sampler._individual_to_pixels(self._sampler._random_individual())
            fitness = float(evaluator(pixels))
            if np.isfinite(fitness) and fitness > self.best_fitness:
                self.best_fitness = fitness
                self.best_solution = pixels.copy()
            self.generation = i
            self.history.append({
                'generation': i,
                'best_fitness': self.best_fitness,
                'current_fitness': fitness,
                'time_elapsed': time.time() - start,
            })
        return self.best_solution, self.best_fitness

    def reset(self) -> None:
        super().reset()
        self._sampler.reset()
