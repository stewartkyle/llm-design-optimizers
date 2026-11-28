"""
Optimization algorithms for physics simulations.
"""

from .base_optimizer import BaseOptimizer
from .genetic_algorithm import GeneticAlgorithm
from .simulated_annealing import SimulatedAnnealing
from .llm_agent import LLMAgent
from .random_search import RandomSearch


class StopOptimization(Exception):
    """Raised to abort an in-progress optimization run.

    Two paths into this exception:
      1. The serial-mode evaluator wrapper checks an external stop signal
         before each call and raises this on the per-eval boundary.
      2. The parallel-mode GA cannot wrap individual worker evals (the
         closure isn't picklable), so it checks an external stop callback
         between generations and raises this from the main loop instead.
    """


__all__ = ['BaseOptimizer', 'GeneticAlgorithm', 'SimulatedAnnealing', 'LLMAgent',
           'RandomSearch', 'StopOptimization']
