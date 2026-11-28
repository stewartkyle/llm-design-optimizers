"""
Abstract base class for all optimization algorithms.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, List, Dict, Any, Callable, Optional


class BaseOptimizer(ABC):
    """
    Abstract base class for optimization algorithms.

    All optimizers must implement methods to:
    - Run optimization given an evaluator function
    - Track optimization history
    - Provide current best solution
    """

    def __init__(self, simulation_type: str, grid_shape: Tuple[int, int],
                 random_seed: Optional[int] = None):
        """
        Initialize optimizer.

        Args:
            simulation_type: 'bridge' or 'wing'
            grid_shape: (height, width) tuple for the solution grid
            random_seed: Optional seed for reproducibility
        """
        if simulation_type not in ('bridge', 'wing'):
            raise ValueError(f"simulation_type must be 'bridge' or 'wing', got '{simulation_type}'")

        self.simulation_type = simulation_type
        self.grid_shape = grid_shape
        self.random_seed = random_seed

        # Initialize random state
        self.rng = np.random.default_rng(random_seed)

        # Optimization state
        self.best_solution = None
        self.best_fitness = float('-inf')
        self.history: List[Dict[str, Any]] = []
        self.generation = 0

    @abstractmethod
    def optimize(self, evaluator: Callable[[np.ndarray], float],
                 max_generations: int,
                 convergence_threshold: Optional[float] = None) -> Tuple[np.ndarray, float]:
        """
        Run optimization to find best solution.

        Args:
            evaluator: Function that takes a pixel array and returns fitness.
                       Should return -inf for invalid designs (feasibility is
                       tested via np.isfinite, not a magnitude threshold).
            max_generations: Maximum number of generations/iterations to run
            convergence_threshold: Optional early stopping threshold

        Returns:
            best_solution: 2D pixel array of the best design found
            best_fitness: Fitness value of the best solution
        """
        pass

    def get_current_solution(self) -> Optional[np.ndarray]:
        """
        Get the current best solution.

        Returns:
            2D numpy array representing the best design found so far,
            or None if optimization hasn't started.
        """
        return self.best_solution.copy() if self.best_solution is not None else None

    def get_history(self) -> List[Dict[str, Any]]:
        """
        Get the full optimization history.

        Returns:
            List of dictionaries, one per generation, containing:
            - generation: Generation number
            - best_fitness: Best fitness in that generation
            - mean_fitness: Mean fitness of population
            - diversity: Population diversity metric
            - time_elapsed: Time since optimization started
        """
        return self.history.copy()

    def reset(self) -> None:
        """Reset optimizer to initial state."""
        self.best_solution = None
        self.best_fitness = float('-inf')
        self.history = []
        self.generation = 0
        # Re-initialize RNG with same seed for reproducibility
        self.rng = np.random.default_rng(self.random_seed)
