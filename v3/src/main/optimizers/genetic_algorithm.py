"""
Genetic Algorithm optimizer with unrestricted and restricted representation modes.

Supports:
- Unrestricted (pixel): Direct grid manipulation for baseline comparison
- Restricted (parametric): Domain-specific encodings for efficient search
  - Bridge: Line segments (1-10 lines with thickness and material)
  - Wing: NACA 4-digit airfoil parameters
"""

import numpy as np
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple, List, Dict, Any, Callable, Optional
from .base_optimizer import BaseOptimizer
from .utils import rasterize_bridge_lines, rasterize_naca, get_thickness_range
from . import multi_objective as mo


# Worker-process state for parallel population evaluation.
#
# `_WORKER_EVALUATOR` is set once per worker by `_worker_init` (run as the
# `ProcessPoolExecutor` initializer), so the (possibly heavy) evaluator only
# crosses the pickle boundary once per worker -- not once per call. Workers
# then receive only pixel arrays via `pool.map(_worker_evaluate, ...)`.
_WORKER_EVALUATOR: Optional[Callable] = None


def _worker_init(evaluator: Callable) -> None:
    global _WORKER_EVALUATOR
    _WORKER_EVALUATOR = evaluator


def _worker_evaluate(pixel_array: np.ndarray):
    return _WORKER_EVALUATOR(pixel_array)


class GeneticAlgorithm(BaseOptimizer):
    """
    Genetic Algorithm optimizer with support for multiple representations.

    Two representation modes:
    - 'pixel': Direct manipulation of grid cells (unrestricted search)
    - 'parametric': Higher-level domain-specific encoding (restricted search)
    """

    def __init__(self, simulation_type: str, grid_shape: Tuple[int, int],
                 representation: str = 'parametric',
                 population_size: int = 50,
                 mutation_rate: float = 0.05,
                 elitism_fraction: float = 0.05,
                 tournament_size: int = 3,
                 max_lines: int = 10,
                 thickness_overrides: Optional[Dict[str, int]] = None,
                 multi_objective: bool = False,
                 archive_max_size: int = 100,
                 random_seed: Optional[int] = None,
                 n_workers: Optional[int] = None):
        """
        Initialize Genetic Algorithm optimizer.

        Args:
            simulation_type: 'bridge' or 'wing'
            grid_shape: (height, width) tuple
            representation: 'pixel' for unrestricted, 'parametric' for restricted
            population_size: Number of individuals in population
            mutation_rate: Base probability of mutation
            elitism_fraction: Fraction of top individuals to preserve
            tournament_size: Number of individuals in tournament selection
            max_lines: Maximum line segments for bridge parametric mode
            thickness_overrides: Optional overrides for the auto-scaled thickness
                range (see utils.get_thickness_range). Used for bridge parametric mode.
            random_seed: Optional seed for reproducibility
            n_workers: If > 1, evaluate the population in parallel using a
                ProcessPoolExecutor with this many worker processes. The
                evaluator passed to optimize() must be picklable. Selection,
                crossover, and mutation always run on the main process and
                continue to consume `self.rng` in the same order, so runs
                with the same seed are bit-for-bit reproducible across
                worker counts. None or <=1 keeps the serial path.
        """
        super().__init__(simulation_type, grid_shape, random_seed)

        if representation not in ('pixel', 'parametric'):
            raise ValueError(f"representation must be 'pixel' or 'parametric', got '{representation}'")

        self.representation = representation
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.elitism_fraction = elitism_fraction
        self.tournament_size = tournament_size
        if self.tournament_size > population_size:
            raise ValueError(f"tournament_size ({tournament_size}) must not exceed population_size ({population_size})")
        self.max_lines = max_lines
        self.thickness_range = get_thickness_range(grid_shape, thickness_overrides)

        # Number of elite individuals to preserve
        self.n_elite = max(1, int(population_size * elitism_fraction))

        # Population storage
        self.population: List[Any] = []
        self.fitness_values: np.ndarray = np.array([])

        # For bridge mode, we need to know the design space bounds
        # These will be set based on typical bridge geometry
        self._bridge_gap_fraction = (0.3, 0.7)  # Gap spans 30%-70% of grid width

        # Multi-objective state
        self.multi_objective = multi_objective
        self.archive_max_size = archive_max_size
        # List of (solution_pixels, objective_vector). Maintained when multi_objective.
        self.pareto_front: List[Tuple[np.ndarray, np.ndarray]] = []
        # Cached rank/crowding for NSGA-II selection (refreshed per generation)
        self._ranks: Optional[np.ndarray] = None
        self._crowding: Optional[np.ndarray] = None
        # Hypervolume reference point, frozen at first non-empty front so HV
        # values are comparable across generations.
        self._hv_ref: Optional[np.ndarray] = None

        # Parallelism state. Pool is created lazily on first parallel eval and
        # torn down at the end of optimize(). Setting `stop_check` lets an
        # external caller (e.g. the UI) abort cleanly between generations
        # when the per-eval wrapper isn't picklable in parallel mode.
        self.n_workers = n_workers if n_workers and n_workers > 1 else None
        self._pool: Optional[ProcessPoolExecutor] = None
        self.stop_check: Optional[Callable[[], bool]] = None

    def optimize(self, evaluator: Callable[[np.ndarray], Any],
                 max_generations: int,
                 convergence_threshold: float = None) -> Tuple[np.ndarray, float]:
        """
        Run genetic algorithm optimization.

        Single-objective: evaluator returns a scalar; selection by tournament on fitness.
        Multi-objective: evaluator returns np.array([f1, f2]) (higher is better);
        selection uses NSGA-II rank + crowding distance, and a Pareto archive is
        maintained alongside the population.

        Args:
            evaluator: Function that takes pixel array, returns scalar fitness
                (single-objective) or 2-element vector (multi-objective).
                Invalid designs return -inf or [-inf, -inf] respectively.
            max_generations: Maximum generations to run
            convergence_threshold: Stop if best fitness exceeds this value
                (single-objective only; ignored in multi-objective mode).

        Returns:
            best_solution: Best pixel array found.
            best_fitness: Scalar best fitness (multi-objective: highest f1 in archive).
        """
        start_time = time.time()

        if self.multi_objective:
            return self._optimize_multi_objective(evaluator, max_generations, start_time)

        try:
            # Initialize population
            self._initialize_population()

            # Evaluate initial population
            self.fitness_values = self._evaluate_population(evaluator)
            self._update_best()
            self._record_history(0, start_time)

            # Main evolution loop
            for gen in range(1, max_generations + 1):
                self._check_stop()
                self.generation = gen

                # Create next generation
                next_population = []

                # Elitism: copy top individuals
                elite_indices = np.argsort(self.fitness_values)[-self.n_elite:]
                elite_fitness = self.fitness_values[elite_indices]
                for idx in elite_indices:
                    next_population.append(self._copy_individual(self.population[idx]))

                # Fill rest of population with offspring
                while len(next_population) < self.population_size:
                    # Selection
                    parent1 = self._tournament_select()
                    parent2 = self._tournament_select()

                    # Crossover
                    child = self._crossover(parent1, parent2)

                    # Mutation
                    child = self._mutate(child)

                    next_population.append(child)

                self.population = next_population

                # Evaluate new population (skip elites at indices 0..n_elite-1)
                elite_dst = np.arange(self.n_elite)
                self.fitness_values = self._evaluate_population(
                    evaluator, skip_indices=elite_dst, known_fitness=elite_fitness)
                self._update_best()
                self._record_history(gen, start_time)

                # Check convergence
                if convergence_threshold is not None:
                    if self.best_fitness >= convergence_threshold:
                        break

            return self.best_solution.copy(), self.best_fitness
        finally:
            self._close_pool()

    def _optimize_multi_objective(self, evaluator: Callable[[np.ndarray], np.ndarray],
                                  max_generations: int, start_time: float
                                  ) -> Tuple[np.ndarray, float]:
        """NSGA-II generational loop. Maintains a Pareto archive."""
        try:
            self._initialize_population()

            # Evaluate initial population (returns shape (N, 2))
            self.fitness_values = self._evaluate_population_mo(evaluator)
            self._refresh_ranks_and_crowding()
            self._update_pareto_archive_from_population()
            self._record_history(0, start_time)

            for gen in range(1, max_generations + 1):
                self._check_stop()
                self.generation = gen

                # Generate offspring of size N via tournament + crossover + mutation
                offspring = []
                for _ in range(self.population_size):
                    p1 = self._nsga2_select()
                    p2 = self._nsga2_select()
                    child = self._crossover(p1, p2)
                    child = self._mutate(child)
                    offspring.append(child)

                # Evaluate offspring (parallel when n_workers > 1)
                offspring_fitness = self._evaluate_individuals_mo(offspring, evaluator)

                # Combine parent + offspring (size 2N) and select N for next generation
                combined_pop = self.population + offspring
                combined_fit = np.vstack([self.fitness_values, offspring_fitness])
                self.population, self.fitness_values = self._nsga2_environmental_select(
                    combined_pop, combined_fit)
                self._refresh_ranks_and_crowding()
                self._update_pareto_archive_from_population()
                self._record_history(gen, start_time)

            # Backwards-compatible scalar return: best-f1 archive member
            if self.pareto_front:
                best_idx = int(np.argmax([obj[0] for _, obj in self.pareto_front]))
                self.best_solution = self.pareto_front[best_idx][0].copy()
                self.best_fitness = float(self.pareto_front[best_idx][1][0])
            else:
                self.best_solution = self._individual_to_pixels(self.population[0])
                self.best_fitness = -1.0
            return self.best_solution.copy(), self.best_fitness
        finally:
            self._close_pool()

    def get_pareto_front(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return a copy of the current Pareto archive."""
        return [(sol.copy(), obj.copy()) for sol, obj in self.pareto_front]

    def _initialize_population(self) -> None:
        """Initialize population based on representation mode."""
        self.population = []

        for _ in range(self.population_size):
            if self.representation == 'pixel':
                individual = self._random_pixel_individual()
            else:  # parametric
                if self.simulation_type == 'bridge':
                    individual = self._random_bridge_lines()
                else:  # wing
                    individual = self._random_naca_params()
            self.population.append(individual)

    def _random_pixel_individual(self) -> np.ndarray:
        """Create random pixel-based individual."""
        height, width = self.grid_shape

        if self.simulation_type == 'bridge':
            # For bridge: values 0, 1, 2 with low density
            # Sparse initialization to have a chance of connectivity
            density = 0.1  # 10% fill
            individual = np.zeros(self.grid_shape, dtype=np.int32)
            mask = self.rng.random(self.grid_shape) < density
            # Randomly assign material 1 or 2 where mask is True
            materials = self.rng.integers(1, 3, size=self.grid_shape)
            individual[mask] = materials[mask]
        else:  # wing
            # For wing: values 0, 1
            density = 0.05  # 5% fill for wing
            individual = (self.rng.random(self.grid_shape) < density).astype(np.int32)

        return individual

    def _random_bridge_lines(self) -> List[Dict]:
        """Create random bridge represented as line segments.

        Always includes at least one spanning line that connects the
        abutments to ensure structural connectivity.
        """
        n_lines = self.rng.integers(3, self.max_lines + 1)
        lines = []

        # Platform height is typically 20% of grid height
        # Abutment zone is y=0 to platform_height, so deck level is around y=0.15-0.2
        # We need material within this zone to connect to abutments
        platform_frac = 0.2  # Match default in BridgeSimulation
        deck_y_frac = platform_frac * 0.8  # Place deck within platform height

        tr = self.thickness_range

        # First line always spans from left abutment to right abutment
        # at deck level - this ensures connectivity
        spanning_line = {
            'x1': 0.0,  # Left abutment
            'y1': deck_y_frac,
            'x2': 1.0,  # Right abutment
            'y2': deck_y_frac,  # Same level to ensure flat deck
            'thickness': int(self.rng.integers(tr['spanning_min'], tr['spanning_max'] + 1)),
            'material': int(self.rng.integers(1, 3))
        }
        lines.append(spanning_line)

        # Additional lines for structural support (arches, trusses, etc.)
        for _ in range(n_lines - 1):
            # Bias toward starting/ending at abutments
            if self.rng.random() < 0.5:
                # Support line connected to deck
                x1 = self.rng.choice([0.0, 1.0, self.rng.uniform(0.0, 1.0)])
                x2 = self.rng.uniform(0.0, 1.0)
            else:
                x1 = self.rng.uniform(0.0, 1.0)
                x2 = self.rng.uniform(0.0, 1.0)

            line = {
                'x1': x1,
                'y1': self.rng.uniform(0.0, 0.5),  # Lower half of grid
                'x2': x2,
                'y2': self.rng.uniform(0.0, 0.5),
                'thickness': int(self.rng.integers(tr['support_min'], tr['support_max'] + 1)),
                'material': int(self.rng.integers(1, 3))
            }
            lines.append(line)

        return lines

    def _random_naca_params(self) -> Dict:
        """Create random NACA airfoil parameters."""
        return {
            'max_camber': self.rng.uniform(0.0, 0.09),
            'camber_position': self.rng.uniform(0.1, 0.9),
            'max_thickness': self.rng.uniform(0.05, 0.25),
            'chord_fraction': self.rng.uniform(0.3, 0.8),
            'center_y': self.rng.uniform(0.3, 0.7),
            'angle_of_attack': self.rng.uniform(-15.0, 15.0)
        }

    def _copy_individual(self, individual: Any) -> Any:
        """Deep copy an individual."""
        if self.representation == 'pixel':
            return individual.copy()
        elif self.simulation_type == 'bridge':
            return [line.copy() for line in individual]
        else:  # wing parametric
            return individual.copy()

    def _individual_to_pixels(self, individual: Any) -> np.ndarray:
        """Convert individual (any representation) to pixel array."""
        if self.representation == 'pixel':
            return individual.copy()

        if self.simulation_type == 'bridge':
            return rasterize_bridge_lines(individual, self.grid_shape, self._bridge_gap_fraction)
        else:  # wing
            return rasterize_naca(individual, self.grid_shape)

    def _evaluate_population(self, evaluator: Callable[[np.ndarray], float],
                             skip_indices: np.ndarray = None,
                             known_fitness: np.ndarray = None) -> np.ndarray:
        """Evaluate fitness for all individuals in population.

        Args:
            evaluator: Function that takes pixel array, returns fitness
            skip_indices: Indices to skip (already evaluated, e.g. elites)
            known_fitness: Fitness values for skipped indices
        """
        fitness = np.zeros(self.population_size)

        skip_set: Optional[set] = None
        if skip_indices is not None and known_fitness is not None:
            fitness[skip_indices] = known_fitness
            skip_set = set(skip_indices.tolist())

        indices_to_eval = [i for i in range(self.population_size)
                           if skip_set is None or i not in skip_set]
        pixel_arrays = [self._individual_to_pixels(self.population[i]) for i in indices_to_eval]
        results = self._evaluate_pixels_batch(pixel_arrays, evaluator)
        for idx, value in zip(indices_to_eval, results):
            fitness[idx] = value
        return fitness

    def _evaluate_population_mo(self, evaluator: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Multi-objective evaluation. Returns (population_size, 2) array."""
        return self._evaluate_individuals_mo(self.population, evaluator)

    def _evaluate_individuals_mo(self, individuals: List[Any],
                                 evaluator: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """Multi-objective evaluation of any list of individuals (offspring or population).
        Returns (len(individuals), 2) array."""
        pixel_arrays = [self._individual_to_pixels(ind) for ind in individuals]
        results = self._evaluate_pixels_batch(pixel_arrays, evaluator)
        return np.array(results)

    def _evaluate_pixels_batch(self, pixel_arrays: List[np.ndarray],
                               evaluator: Callable) -> List:
        """Run `evaluator` on each pixel array, optionally in parallel.

        Order of returned values matches `pixel_arrays`. Selection/crossover/
        mutation upstream consume `self.rng` deterministically, and the
        evaluator is a pure function of the pixel array, so the parallel and
        serial paths produce identical fitness arrays for the same seed.
        """
        if not pixel_arrays:
            return []
        if self.n_workers is None:
            return [evaluator(pixels) for pixels in pixel_arrays]
        pool = self._get_or_create_pool(evaluator)
        # `pool.map` preserves input order and blocks until all tasks complete.
        return list(pool.map(_worker_evaluate, pixel_arrays))

    def _get_or_create_pool(self, evaluator: Callable) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.n_workers,
                initializer=_worker_init,
                initargs=(evaluator,),
            )
        return self._pool

    def _close_pool(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def _check_stop(self) -> None:
        """Raise StopOptimization if the external stop signal is set.

        Called between generations so parallel runs can be aborted promptly
        without needing the per-eval wrapper to be picklable.
        """
        if self.stop_check is not None and self.stop_check():
            from . import StopOptimization
            raise StopOptimization()

    def _refresh_ranks_and_crowding(self) -> None:
        """Recompute and cache NSGA-II rank + crowding distance for the current
        population. Called after every population change in multi-objective mode."""
        F = self.fitness_values
        ranks = np.zeros(len(F), dtype=int)
        crowding = np.zeros(len(F))
        fronts = mo.non_dominated_sort(F)
        for rank, front in enumerate(fronts):
            ranks[front] = rank
            crowding[front] = mo.crowding_distance(F, front)
        self._ranks = ranks
        self._crowding = crowding

    def _update_pareto_archive_from_population(self) -> None:
        """Insert every population member into the Pareto archive, then sync
        best_solution / best_fitness to the highest-load-capacity front member
        so the UI's live progress reflects current archive state."""
        for ind, obj in zip(self.population, self.fitness_values):
            pixels = self._individual_to_pixels(ind)
            self.pareto_front = mo.update_archive(
                self.pareto_front, pixels, obj, max_size=self.archive_max_size)
        if self.pareto_front:
            best_idx = int(np.argmax([obj[0] for _, obj in self.pareto_front]))
            self.best_solution = self.pareto_front[best_idx][0].copy()
            self.best_fitness = float(self.pareto_front[best_idx][1][0])

    def _nsga2_select(self) -> Any:
        """Tournament selection using cached (rank, crowding) — lower rank wins,
        ties broken by higher crowding distance."""
        i, j = self.rng.choice(self.population_size, size=2, replace=False)
        if self._ranks[i] < self._ranks[j]:
            winner = i
        elif self._ranks[j] < self._ranks[i]:
            winner = j
        else:
            winner = i if self._crowding[i] >= self._crowding[j] else j
        return self._copy_individual(self.population[winner])

    def _nsga2_environmental_select(self, combined_pop: List[Any],
                                    combined_fit: np.ndarray) -> Tuple[List[Any], np.ndarray]:
        """NSGA-II survival: pick population_size individuals from a 2N pool by
        front rank, breaking ties on the overflowing front by crowding distance."""
        fronts = mo.non_dominated_sort(combined_fit)
        chosen: List[int] = []
        for front in fronts:
            if len(chosen) + len(front) <= self.population_size:
                chosen.extend(front.tolist())
                if len(chosen) == self.population_size:
                    break
            else:
                # Overflow: take highest-crowding members of this front
                remaining = self.population_size - len(chosen)
                cd = mo.crowding_distance(combined_fit, front)
                order = np.argsort(-cd)  # descending
                chosen.extend(front[order[:remaining]].tolist())
                break

        new_pop = [self._copy_individual(combined_pop[i]) for i in chosen]
        new_fit = combined_fit[chosen].copy()
        return new_pop, new_fit

    def _update_best(self) -> None:
        """Update best solution if current population has a better one.

        The `best_solution is None` clause adopts a design on the first call even
        when it does not improve on the initial -inf best: if every design is
        structurally invalid (all fitness == -inf, the invalid sentinel),
        `-inf > -inf` is False, so without this guard best_solution would stay
        None and optimize()'s `best_solution.copy()` would crash. best_fitness
        then stays -inf (the truthful "no valid design found yet" value),
        matching the SA / LLM / multi-objective fallbacks. Reachable for an
        all-invalid pixel-baseline run.
        """
        best_idx = np.argmax(self.fitness_values)

        if self.best_solution is None or self.fitness_values[best_idx] > self.best_fitness:
            self.best_fitness = self.fitness_values[best_idx]
            self.best_solution = self._individual_to_pixels(self.population[best_idx])

    def _tournament_select(self) -> Any:
        """Select individual using tournament selection."""
        indices = self.rng.choice(self.population_size, size=self.tournament_size, replace=False)
        best_idx = indices[np.argmax(self.fitness_values[indices])]
        return self._copy_individual(self.population[best_idx])

    def _crossover(self, parent1: Any, parent2: Any) -> Any:
        """Perform crossover between two parents."""
        if self.representation == 'pixel':
            return self._crossover_pixel(parent1, parent2)
        elif self.simulation_type == 'bridge':
            return self._crossover_bridge_lines(parent1, parent2)
        else:  # wing
            return self._crossover_naca(parent1, parent2)

    def _crossover_pixel(self, parent1: np.ndarray, parent2: np.ndarray) -> np.ndarray:
        """Uniform crossover for pixel representation."""
        mask = self.rng.random(self.grid_shape) < 0.5
        child = np.where(mask, parent1, parent2)
        return child

    def _crossover_bridge_lines(self, parent1: List[Dict], parent2: List[Dict]) -> List[Dict]:
        """Crossover for bridge line representation.

        Index 0 of every individual is the spanning deck line (anchors both
        abutments). The child's index 0 is randomly inherited from parent1[0]
        or parent2[0]; the remaining slots are sampled without replacement
        from the combined non-spanning tails of both parents.
        """
        spanning = parent1[0] if self.rng.random() < 0.5 else parent2[0]
        tail_pool = parent1[1:] + parent2[1:]
        tail_budget = self.max_lines - 1

        if len(tail_pool) <= tail_budget:
            tails = tail_pool
        else:
            indices = self.rng.choice(len(tail_pool), size=tail_budget, replace=False)
            tails = [tail_pool[i] for i in indices]

        return [spanning.copy()] + [line.copy() for line in tails]

    def _crossover_naca(self, parent1: Dict, parent2: Dict) -> Dict:
        """Blend crossover for NACA parameters."""
        child = {}

        for key in parent1:
            # Random blend weight for each parameter
            alpha = self.rng.uniform(0.0, 1.0)
            child[key] = alpha * parent1[key] + (1 - alpha) * parent2[key]

        return child

    def _mutate(self, individual: Any) -> Any:
        """Apply mutation to an individual."""
        if self.representation == 'pixel':
            return self._mutate_pixel(individual)
        elif self.simulation_type == 'bridge':
            return self._mutate_bridge_lines(individual)
        else:  # wing
            return self._mutate_naca(individual)

    def _mutate_pixel(self, individual: np.ndarray) -> np.ndarray:
        """Mutate pixel representation."""
        mutated = individual.copy()

        # Per-pixel mutation probability
        mask = self.rng.random(self.grid_shape) < self.mutation_rate

        if self.simulation_type == 'bridge':
            # For bridge, cycle through 0 -> 1 -> 2 -> 0
            mutated[mask] = (mutated[mask] + 1) % 3
        else:  # wing
            # For wing, flip bits
            mutated[mask] = 1 - mutated[mask]

        return mutated

    def _mutate_bridge_lines(self, lines: List[Dict]) -> List[Dict]:
        """Mutate bridge line representation."""
        mutated = [line.copy() for line in lines]
        tr = self.thickness_range
        step = tr['mutation_step']

        for idx, line in enumerate(mutated):
            if self.rng.random() < self.mutation_rate:
                # Spanning line geometry (x1=0, x2=1, y1=y2=deck_y_frac) is
                # locked so the deck always anchors both abutments. Only
                # thickness and material may mutate at index 0.
                if idx == 0:
                    mutation_type = int(self.rng.choice([4, 5]))
                else:
                    mutation_type = int(self.rng.integers(0, 6))

                if mutation_type == 0:
                    # Perturb x1
                    line['x1'] = np.clip(line['x1'] + self.rng.normal(0, 0.1), 0, 1)
                elif mutation_type == 1:
                    # Perturb y1
                    line['y1'] = np.clip(line['y1'] + self.rng.normal(0, 0.1), 0, 1)
                elif mutation_type == 2:
                    # Perturb x2
                    line['x2'] = np.clip(line['x2'] + self.rng.normal(0, 0.1), 0, 1)
                elif mutation_type == 3:
                    # Perturb y2
                    line['y2'] = np.clip(line['y2'] + self.rng.normal(0, 0.1), 0, 1)
                elif mutation_type == 4:
                    # Change thickness within scaled clip range
                    line['thickness'] = int(np.clip(
                        line['thickness'] + self.rng.integers(-step, step + 1),
                        tr['mutation_clip_min'], tr['mutation_clip_max']))
                elif mutation_type == 5:
                    # Change material (1 <-> 2)
                    line['material'] = 3 - line['material']

        # Possibly add or remove a line
        if self.rng.random() < self.mutation_rate:
            if len(mutated) < self.max_lines and self.rng.random() < 0.5:
                # Add a new line
                new_line = {
                    'x1': self.rng.uniform(0.0, 1.0),
                    'y1': self.rng.uniform(0.0, 1.0),
                    'x2': self.rng.uniform(0.0, 1.0),
                    'y2': self.rng.uniform(0.0, 1.0),
                    'thickness': int(self.rng.integers(tr['new_line_min'], tr['new_line_max'] + 1)),
                    'material': int(self.rng.integers(1, 3))
                }
                mutated.append(new_line)
            elif len(mutated) > 1:
                # Remove a random non-spanning line (index 0 is the spanning
                # deck line that anchors the bridge to both abutments)
                idx = self.rng.integers(1, len(mutated))
                mutated.pop(idx)

        # Ensure at least one line
        if len(mutated) == 0:
            mutated.append({
                'x1': self.rng.uniform(0.0, 1.0),
                'y1': self.rng.uniform(0.0, 1.0),
                'x2': self.rng.uniform(0.0, 1.0),
                'y2': self.rng.uniform(0.0, 1.0),
                'thickness': int(self.rng.integers(tr['new_line_min'], tr['new_line_max'] + 1)),
                'material': int(self.rng.integers(1, 3))
            })

        return mutated

    def _mutate_naca(self, params: Dict) -> Dict:
        """Mutate NACA airfoil parameters."""
        mutated = params.copy()

        # Parameter ranges for clipping
        ranges = {
            'max_camber': (0.0, 0.09),
            'camber_position': (0.1, 0.9),
            'max_thickness': (0.05, 0.25),
            'chord_fraction': (0.3, 0.8),
            'center_y': (0.3, 0.7),
            'angle_of_attack': (-15.0, 15.0)
        }

        # Standard deviations for mutations (scaled to parameter range)
        std_devs = {
            'max_camber': 0.01,
            'camber_position': 0.05,
            'max_thickness': 0.02,
            'chord_fraction': 0.05,
            'center_y': 0.05,
            'angle_of_attack': 2.0
        }

        for key in mutated:
            if self.rng.random() < self.mutation_rate:
                # Gaussian perturbation
                mutated[key] += self.rng.normal(0, std_devs[key])
                # Clip to valid range
                mutated[key] = np.clip(mutated[key], ranges[key][0], ranges[key][1])

        return mutated

    def _record_history(self, generation: int, start_time: float) -> None:
        """Record optimization history for this generation."""
        if self.multi_objective:
            front_F = np.array([obj for _, obj in self.pareto_front]) if self.pareto_front else np.empty((0, 2))
            # Reference point for hypervolume: frozen at the first non-empty
            # front so HV is comparable across generations. Without freezing,
            # the ref drifts whenever a worse-f2 design joins the front, which
            # can inflate HV without any actual front improvement.
            if self._hv_ref is None and len(front_F):
                self._hv_ref = np.array([0.0, float(front_F[:, 1].min()) - 1.0])
            ref = self._hv_ref if self._hv_ref is not None else np.array([0.0, -1.0])
            hv = mo.hypervolume_2d(front_F, ref)
            best_f1 = float(front_F[:, 0].max()) if len(front_F) else -1.0
            record = {
                'generation': generation,
                'best_fitness': best_f1,
                'pareto_size': len(self.pareto_front),
                'hypervolume_2d': hv,
                'pareto_front': [obj.tolist() for _, obj in self.pareto_front],
                'time_elapsed': time.time() - start_time,
            }
            self.history.append(record)
            return

        # Calculate diversity (number of unique fitness values, rough proxy)
        unique_fitness = len(np.unique(np.round(self.fitness_values, 4)))

        # Structurally valid designs score a finite fitness; invalid designs
        # return the non-finite -inf sentinel. Count and average over the finite
        # subset so the sentinel can't poison the mean (np.mean of an array
        # holding -inf is -inf), and so a structurally valid design still counts
        # as valid even when its score is <= 0 (a wing's valid L/D may be
        # negative). best_fitness stays the true running best (-inf only while no
        # valid design has been found yet).
        finite_mask = np.isfinite(self.fitness_values)
        valid_count = int(np.sum(finite_mask))
        valid_fitness = self.fitness_values[finite_mask]
        mean_valid = float(np.mean(valid_fitness)) if valid_count > 0 else 0.0

        record = {
            'generation': generation,
            'best_fitness': float(self.best_fitness),
            'mean_fitness': mean_valid,
            'mean_valid_fitness': mean_valid,
            'valid_count': valid_count,
            'diversity': unique_fitness,
            'time_elapsed': time.time() - start_time
        }

        self.history.append(record)

    def reset(self) -> None:
        """Reset optimizer to initial state."""
        super().reset()
        self.population = []
        self.fitness_values = np.array([])
        self.pareto_front = []
        self._ranks = None
        self._crowding = None
        self._hv_ref = None
        self._close_pool()

    def get_population_stats(self) -> Dict[str, Any]:
        """Get current population statistics.

        Single-objective: aggregates over the 1-D scalar fitness array.
        Multi-objective: scalar aggregates don't apply to the 2-D objective
        matrix, so we return archive-level stats instead.
        """
        if self.multi_objective:
            return {
                'population_size': self.population_size,
                'representation': self.representation,
                'simulation_type': self.simulation_type,
                'multi_objective': True,
                'pareto_size': len(self.pareto_front),
            }

        # Valid designs score a finite fitness; invalid designs are the -inf
        # sentinel. Aggregate over the finite subset so the sentinel can't
        # poison mean/std/min (see _record_history).
        finite_mask = np.isfinite(self.fitness_values)
        valid_fitness = self.fitness_values[finite_mask]
        has_valid = len(valid_fitness) > 0

        return {
            'population_size': self.population_size,
            'valid_count': int(np.sum(finite_mask)),
            'best_fitness': float(np.max(valid_fitness)) if has_valid else float('-inf'),
            'mean_fitness': float(np.mean(valid_fitness)) if has_valid else 0.0,
            'mean_valid_fitness': float(np.mean(valid_fitness)) if has_valid else 0.0,
            'std_fitness': float(np.std(valid_fitness)) if has_valid else 0.0,
            'min_fitness': float(np.min(valid_fitness)) if has_valid else 0.0,
            'representation': self.representation,
            'simulation_type': self.simulation_type
        }
