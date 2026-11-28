"""
Simulated Annealing optimizer with unrestricted and restricted representation modes.

Supports:
- Unrestricted (pixel): Direct grid manipulation for baseline comparison
- Restricted (parametric): Domain-specific encodings for efficient search
  - Bridge: Line segments (1-10 lines with thickness and material)
  - Wing: NACA 4-digit airfoil parameters
"""

import numpy as np
import time
from typing import Tuple, List, Dict, Any, Callable, Optional
from .base_optimizer import BaseOptimizer
from .utils import rasterize_bridge_lines, rasterize_naca, get_thickness_range
from . import multi_objective as mo


class SimulatedAnnealing(BaseOptimizer):
    """
    Simulated Annealing optimizer with support for multiple representations.

    Uses Metropolis criterion for acceptance: always accept improvements,
    accept worse solutions with probability exp(delta / T) to escape local optima.
    Temperature decreases geometrically, with optional reheating when stuck.
    """

    def __init__(self, simulation_type: str, grid_shape: Tuple[int, int],
                 representation: str = 'parametric',
                 initial_temperature: Optional[float] = None,
                 cooling_rate: float = 0.97,
                 min_temperature: float = 1e-6,
                 reheat_patience: int = 100,
                 max_lines: int = 10,
                 thickness_overrides: Optional[Dict[str, int]] = None,
                 multi_objective: bool = False,
                 archive_max_size: int = 100,
                 incomparable_accept_prob: float = 0.5,
                 random_seed: Optional[int] = None):
        """
        Initialize Simulated Annealing optimizer.

        Args:
            simulation_type: 'bridge' or 'wing'
            grid_shape: (height, width) tuple
            representation: 'pixel' for unrestricted, 'parametric' for restricted
            initial_temperature: Starting temperature (auto-scaled if None)
            cooling_rate: Geometric cooling factor, T = T * cooling_rate
            min_temperature: Stop cooling below this value
            reheat_patience: Reheat after this many iterations without improvement
            max_lines: Maximum line segments for bridge parametric mode
            thickness_overrides: Optional overrides for the auto-scaled thickness
                range (see utils.get_thickness_range). Used for bridge parametric mode.
            multi_objective: If True, run AMOSA-style archive-based SA over a
                2-element objective vector instead of scalar fitness.
            archive_max_size: Maximum size of the Pareto archive in multi-objective mode.
            incomparable_accept_prob: Acceptance probability when the neighbor and
                current solution are mutually non-dominated (multi-objective mode).
            random_seed: Optional seed for reproducibility
        """
        super().__init__(simulation_type, grid_shape, random_seed)

        if representation not in ('pixel', 'parametric'):
            raise ValueError(f"representation must be 'pixel' or 'parametric', got '{representation}'")

        self.representation = representation
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.min_temperature = min_temperature
        self.reheat_patience = reheat_patience
        self.max_lines = max_lines
        self.thickness_range = get_thickness_range(grid_shape, thickness_overrides)

        self._bridge_gap_fraction = (0.3, 0.7)

        # SA state
        self.temperature = initial_temperature
        self.current_solution: Any = None  # Current individual (parametric or pixel)
        self.current_fitness = float('-inf')

        # Multi-objective state
        self.multi_objective = multi_objective
        self.archive_max_size = archive_max_size
        self.incomparable_accept_prob = incomparable_accept_prob
        self.pareto_front: List[Tuple[np.ndarray, np.ndarray]] = []
        # Multi-objective current state (used in lieu of scalar current_fitness)
        self.current_objectives: Optional[np.ndarray] = None
        # Tracked objective ranges for normalization in the Metropolis step
        self._obj_ranges: np.ndarray = np.array([1.0, 1.0])
        # Hypervolume reference point, frozen at first non-empty front so HV
        # values are comparable across generations.
        self._hv_ref: Optional[np.ndarray] = None

    def optimize(self, evaluator: Callable[[np.ndarray], Any],
                 max_generations: int,
                 convergence_threshold: Optional[float] = None) -> Tuple[np.ndarray, float]:
        """
        Run simulated annealing optimization.

        Single-objective: scalar fitness, Metropolis acceptance.
        Multi-objective: AMOSA-style archive-based SA. The neighbor's relation
        to the current solution drives acceptance:
          - dominates -> accept
          - dominated -> Metropolis on aggregated normalized loss
          - incomparable -> accept with `incomparable_accept_prob`
        A Pareto archive tracks all non-dominated solutions visited.

        Args:
            evaluator: scalar (single-objective) or 2-element vector (multi-objective).
                Invalid designs return -inf or [-inf, -inf].
            max_generations: Maximum iterations to run.
            convergence_threshold: Stop if best fitness exceeds this value
                (single-objective only; ignored in multi-objective mode).

        Returns:
            best_solution: Best pixel array found.
            best_fitness: Scalar best fitness (multi-objective: highest f1 in archive).
        """
        start_time = time.time()

        if self.multi_objective:
            return self._optimize_multi_objective(evaluator, max_generations, start_time)

        # Generate initial solution, retrying until valid (up to 100 attempts).
        # Since we reject infeasible moves, SA must start from a feasible state.
        self.current_solution = self._random_individual()
        pixels = self._individual_to_pixels(self.current_solution)
        self.current_fitness = evaluator(pixels)
        for _ in range(100):
            if np.isfinite(self.current_fitness):
                break
            self.current_solution = self._random_individual()
            pixels = self._individual_to_pixels(self.current_solution)
            self.current_fitness = evaluator(pixels)
        self.best_fitness = self.current_fitness
        self.best_solution = pixels.copy()

        # Auto-scale temperature if not provided
        if self.initial_temperature is None:
            self.initial_temperature = self._auto_scale_temperature(evaluator)
        self.temperature = self.initial_temperature

        self._record_history(0, start_time, accepted=True)

        iterations_without_improvement = 0

        for iteration in range(1, max_generations + 1):
            self.generation = iteration

            # Generate neighbor
            neighbor = self._generate_neighbor()

            # Evaluate neighbor
            neighbor_pixels = self._individual_to_pixels(neighbor)
            neighbor_fitness = evaluator(neighbor_pixels)

            # Reject infeasible neighbors outright -- invalid designs return
            # the non-finite -inf sentinel and are structurally meaningless
            # states with no gradient back to feasibility, not merely "very bad"
            # scores. Feasibility is tested via isfinite (NOT a magnitude
            # threshold) because a valid wing's L/D score is unbounded below and
            # could otherwise collide with a fixed cutoff. Accepting infeasible
            # states causes SA to degenerate into a random walk among them.
            accepted = False
            if np.isfinite(neighbor_fitness):
                delta = neighbor_fitness - self.current_fitness
                if delta > 0:
                    accepted = True
                elif self.temperature > 0:
                    acceptance_prob = np.exp(delta / self.temperature)
                    if self.rng.random() < acceptance_prob:
                        accepted = True

            if accepted:
                self.current_solution = neighbor
                self.current_fitness = neighbor_fitness

            # Track best solution independently
            if self.current_fitness > self.best_fitness:
                self.best_fitness = self.current_fitness
                self.best_solution = neighbor_pixels.copy()
                iterations_without_improvement = 0
            else:
                iterations_without_improvement += 1

            # Cool temperature
            self.temperature *= self.cooling_rate

            # Reheat if stuck
            if iterations_without_improvement >= self.reheat_patience:
                self.temperature = self.initial_temperature * 0.5
                iterations_without_improvement = 0

            self._record_history(iteration, start_time, accepted=accepted)

            # Check convergence
            if convergence_threshold is not None and self.best_fitness >= convergence_threshold:
                break

            # Check minimum temperature
            if self.temperature < self.min_temperature:
                break

        return self.best_solution.copy(), self.best_fitness

    def _optimize_multi_objective(self, evaluator: Callable[[np.ndarray], np.ndarray],
                                  max_generations: int, start_time: float
                                  ) -> Tuple[np.ndarray, float]:
        """AMOSA-style archive-based multi-objective SA."""
        # Find a feasible starting point
        self.current_solution = self._random_individual()
        pixels = self._individual_to_pixels(self.current_solution)
        self.current_objectives = np.array(evaluator(pixels), dtype=float)
        for _ in range(100):
            if not mo.is_invalid(self.current_objectives):
                break
            self.current_solution = self._random_individual()
            pixels = self._individual_to_pixels(self.current_solution)
            self.current_objectives = np.array(evaluator(pixels), dtype=float)

        # Seed archive
        self.pareto_front = mo.update_archive(
            self.pareto_front, pixels, self.current_objectives,
            max_size=self.archive_max_size)

        # Auto-scale temperature based on objective magnitudes. When no feasible
        # start was found -- an all-infeasible search space (e.g. pixel bridges,
        # whose random fills never span the gap) leaves current_objectives at the
        # [-inf, -inf] sentinel -- its norm is inf and t_ratio would become
        # inf/inf = NaN, crashing the neighbor's flip-count. Fall back to a finite
        # default (mirrors the single-objective path's empty-deltas -> 1.0
        # fallback) so SA instead runs the full budget rejecting infeasible
        # neighbors and returns an empty front: the honest "pixel search fails"
        # datum, consistent with GA-pixel.
        if self.initial_temperature is None:
            obj_norm = float(np.linalg.norm(self.current_objectives))
            self.initial_temperature = max(0.1, obj_norm) if np.isfinite(obj_norm) else 1.0
        self.temperature = self.initial_temperature

        self._record_history(0, start_time, accepted=True)

        archive_size_at_last_progress = len(self.pareto_front)
        iters_since_progress = 0

        for iteration in range(1, max_generations + 1):
            self.generation = iteration

            neighbor = self._generate_neighbor()
            neighbor_pixels = self._individual_to_pixels(neighbor)
            neighbor_obj = np.array(evaluator(neighbor_pixels), dtype=float)

            accepted = False
            if not mo.is_invalid(neighbor_obj):
                # Update tracked objective ranges (used for Metropolis loss normalization)
                self._update_obj_ranges(neighbor_obj)

                if mo.dominates(neighbor_obj, self.current_objectives):
                    accepted = True
                elif mo.dominates(self.current_objectives, neighbor_obj):
                    # Aggregated normalized loss for Metropolis
                    delta = (neighbor_obj - self.current_objectives) / np.maximum(self._obj_ranges, 1e-9)
                    loss = float(np.abs(delta[delta < 0]).sum())
                    if self.temperature > 0 and self.rng.random() < np.exp(-loss / self.temperature):
                        accepted = True
                else:
                    # Incomparable
                    if self.rng.random() < self.incomparable_accept_prob:
                        accepted = True

            if accepted:
                self.current_solution = neighbor
                self.current_objectives = neighbor_obj
                prev_size = len(self.pareto_front)
                self.pareto_front = mo.update_archive(
                    self.pareto_front, neighbor_pixels, neighbor_obj,
                    max_size=self.archive_max_size)
                if len(self.pareto_front) != prev_size:
                    archive_size_at_last_progress = len(self.pareto_front)
                    iters_since_progress = 0
                else:
                    iters_since_progress += 1
            else:
                iters_since_progress += 1

            # Sync scalar best for live UI updates
            if self.pareto_front:
                best_idx = int(np.argmax([obj[0] for _, obj in self.pareto_front]))
                self.best_solution = self.pareto_front[best_idx][0].copy()
                self.best_fitness = float(self.pareto_front[best_idx][1][0])

            # Cool
            self.temperature *= self.cooling_rate

            # Reheat when archive stagnates
            if iters_since_progress >= self.reheat_patience:
                self.temperature = self.initial_temperature * 0.5
                iters_since_progress = 0
                # Re-seed current solution from a random archive member.
                # The archive only stores rasterized pixels, so we can only
                # re-seed in pixel mode. For parametric mode we keep
                # current_solution intact -- otherwise current_solution and
                # current_objectives would refer to different designs and
                # subsequent Metropolis comparisons would be meaningless.
                if self.pareto_front and self.representation == 'pixel':
                    sol, obj = self.pareto_front[self.rng.integers(0, len(self.pareto_front))]
                    self.current_solution = sol.copy()
                    self.current_objectives = obj.copy()

            self._record_history(iteration, start_time, accepted=accepted)

            if self.temperature < self.min_temperature:
                break

        # Backwards-compatible scalar return: best-f1 archive member
        if self.pareto_front:
            best_idx = int(np.argmax([obj[0] for _, obj in self.pareto_front]))
            self.best_solution = self.pareto_front[best_idx][0].copy()
            self.best_fitness = float(self.pareto_front[best_idx][1][0])
        else:
            self.best_solution = self._individual_to_pixels(self.current_solution)
            self.best_fitness = -1.0
        return self.best_solution.copy(), self.best_fitness

    def _update_obj_ranges(self, obj: np.ndarray) -> None:
        """Maintain a running max-magnitude per objective for Metropolis scaling."""
        self._obj_ranges = np.maximum(self._obj_ranges, np.abs(obj))

    def get_pareto_front(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return a copy of the current Pareto archive."""
        return [(sol.copy(), obj.copy()) for sol, obj in self.pareto_front]

    def _auto_scale_temperature(self, evaluator: Callable[[np.ndarray], float]) -> float:
        """
        Auto-scale initial temperature so ~80% of worse moves are accepted.

        Generates random neighbors, computes fitness deltas for worse moves,
        and sets T0 = -median(|delta|) / ln(0.8).
        """
        deltas = []

        for _ in range(20):
            neighbor = self._generate_neighbor()
            neighbor_pixels = self._individual_to_pixels(neighbor)
            neighbor_fitness = evaluator(neighbor_pixels)
            # Skip invalid neighbors -- they're outside the search space
            if not np.isfinite(neighbor_fitness):
                continue
            delta = neighbor_fitness - self.current_fitness
            if delta < 0:
                deltas.append(abs(delta))

        if len(deltas) == 0:
            # No valid worse neighbors found; use a reasonable default
            return 1.0

        median_delta = np.median(deltas)
        if median_delta == 0:
            return 1.0

        # T0 such that exp(-median_delta / T0) = 0.8
        t0 = -median_delta / np.log(0.8)
        return t0

    def _random_individual(self) -> Any:
        """Create a random initial solution."""
        if self.representation == 'pixel':
            return self._random_pixel_individual()
        elif self.simulation_type == 'bridge':
            return self._random_bridge_lines()
        else:
            return self._random_naca_params()

    def _random_pixel_individual(self) -> np.ndarray:
        """Create random pixel-based individual."""
        if self.simulation_type == 'bridge':
            density = 0.1
            individual = np.zeros(self.grid_shape, dtype=np.int32)
            mask = self.rng.random(self.grid_shape) < density
            materials = self.rng.integers(1, 3, size=self.grid_shape)
            individual[mask] = materials[mask]
        else:
            density = 0.05
            individual = (self.rng.random(self.grid_shape) < density).astype(np.int32)
        return individual

    def _random_bridge_lines(self) -> List[Dict]:
        """Create random bridge represented as line segments."""
        n_lines = self.rng.integers(3, self.max_lines + 1)
        lines = []

        platform_frac = 0.2
        deck_y_frac = platform_frac * 0.8
        tr = self.thickness_range

        # Spanning line for connectivity
        spanning_line = {
            'x1': 0.0, 'y1': deck_y_frac,
            'x2': 1.0, 'y2': deck_y_frac,
            'thickness': int(self.rng.integers(tr['spanning_min'], tr['spanning_max'] + 1)),
            'material': int(self.rng.integers(1, 3))
        }
        lines.append(spanning_line)

        for _ in range(n_lines - 1):
            if self.rng.random() < 0.5:
                x1 = self.rng.choice([0.0, 1.0, self.rng.uniform(0.0, 1.0)])
                x2 = self.rng.uniform(0.0, 1.0)
            else:
                x1 = self.rng.uniform(0.0, 1.0)
                x2 = self.rng.uniform(0.0, 1.0)

            line = {
                'x1': x1, 'y1': self.rng.uniform(0.0, 0.5),
                'x2': x2, 'y2': self.rng.uniform(0.0, 0.5),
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

    def _individual_to_pixels(self, individual: Any) -> np.ndarray:
        """Convert individual (any representation) to pixel array."""
        if self.representation == 'pixel':
            return individual.copy()

        if self.simulation_type == 'bridge':
            return rasterize_bridge_lines(individual, self.grid_shape, self._bridge_gap_fraction)
        else:
            return rasterize_naca(individual, self.grid_shape)

    def _generate_neighbor(self) -> Any:
        """Generate a neighbor solution via representation-specific perturbation."""
        if self.representation == 'pixel':
            return self._neighbor_pixel()
        elif self.simulation_type == 'bridge':
            return self._neighbor_bridge_lines()
        else:
            return self._neighbor_naca()

    def _temperature_ratio(self) -> float:
        """Ratio of current temperature to initial temperature (1.0 if unknown)."""
        if self.initial_temperature is not None and self.initial_temperature > 0:
            t = self.temperature if self.temperature is not None else self.initial_temperature
            return t / self.initial_temperature
        return 1.0

    def _neighbor_pixel(self) -> np.ndarray:
        """
        Generate pixel neighbor by flipping random cells.

        Flip count is adaptive: more flips at high temperature, fewer as it cools.
        """
        neighbor = self.current_solution.copy()
        grid_size = neighbor.size

        t_ratio = self._temperature_ratio()
        n_flips = max(1, int(t_ratio * grid_size * 0.01))

        # Select random positions to flip
        flat_indices = self.rng.choice(grid_size, size=n_flips, replace=False)
        rows, cols = np.unravel_index(flat_indices, self.grid_shape)

        if self.simulation_type == 'bridge':
            # Cycle 0 -> 1 -> 2 -> 0
            for r, c in zip(rows, cols):
                neighbor[r, c] = (neighbor[r, c] + 1) % 3
        else:
            # Flip 0 <-> 1
            for r, c in zip(rows, cols):
                neighbor[r, c] = 1 - neighbor[r, c]

        return neighbor

    def _neighbor_bridge_lines(self) -> List[Dict]:
        """
        Generate bridge parametric neighbor.

        With probability 0.7: perturb one random parameter of one random line.
        With probability 0.15: add a random line (if below max_lines).
        With probability 0.15: remove a random line (if more than 1 line).
        """
        neighbor = [line.copy() for line in self.current_solution]

        t_ratio = self._temperature_ratio()
        sigma_scale = max(0.01, t_ratio)
        tr = self.thickness_range
        step = tr['mutation_step']

        r = self.rng.random()

        # Choose action: perturb (70%), add (15%), remove (15%). When add/remove
        # is impossible at the current length, fall back to perturbation so the
        # neighborhood is always defined. Pre-fix, the [0.7, 0.85) range was
        # routed to perturb at len<=1, blocking the add path and trapping SA
        # at the spanning line once it shrank there.
        if r < 0.7:
            action = 'perturb'
        elif r < 0.85:
            action = 'add' if len(neighbor) < self.max_lines else 'perturb'
        else:
            action = 'remove' if len(neighbor) > 1 else 'perturb'

        if action == 'perturb':
            line_idx = int(self.rng.integers(0, len(neighbor)))
            # Spanning line geometry (x1=0, x2=1, y1=y2=deck_y_frac) is
            # locked so the deck always anchors both abutments. Only
            # thickness and material may mutate at index 0.
            if line_idx == 0:
                param_choice = int(self.rng.choice([4, 5]))
            else:
                param_choice = int(self.rng.integers(0, 6))

            if param_choice == 0:
                neighbor[line_idx]['x1'] = np.clip(
                    neighbor[line_idx]['x1'] + self.rng.normal(0, 0.1 * sigma_scale), 0, 1)
            elif param_choice == 1:
                neighbor[line_idx]['y1'] = np.clip(
                    neighbor[line_idx]['y1'] + self.rng.normal(0, 0.1 * sigma_scale), 0, 1)
            elif param_choice == 2:
                neighbor[line_idx]['x2'] = np.clip(
                    neighbor[line_idx]['x2'] + self.rng.normal(0, 0.1 * sigma_scale), 0, 1)
            elif param_choice == 3:
                neighbor[line_idx]['y2'] = np.clip(
                    neighbor[line_idx]['y2'] + self.rng.normal(0, 0.1 * sigma_scale), 0, 1)
            elif param_choice == 4:
                neighbor[line_idx]['thickness'] = int(np.clip(
                    neighbor[line_idx]['thickness'] + self.rng.integers(-step, step + 1),
                    tr['mutation_clip_min'], tr['mutation_clip_max']))
            elif param_choice == 5:
                neighbor[line_idx]['material'] = 3 - neighbor[line_idx]['material']

        elif action == 'add':
            # Bias support lines toward the abutments (matches GA's initial
            # population) so newly-added lines are more likely to attach to
            # existing structure rather than float in the gap.
            if self.rng.random() < 0.5:
                x1 = float(self.rng.choice([0.0, 1.0, self.rng.uniform(0.0, 1.0)]))
                x2 = float(self.rng.uniform(0.0, 1.0))
            else:
                x1 = float(self.rng.uniform(0.0, 1.0))
                x2 = float(self.rng.uniform(0.0, 1.0))
            new_line = {
                'x1': x1,
                'y1': float(self.rng.uniform(0.0, 0.5)),
                'x2': x2,
                'y2': float(self.rng.uniform(0.0, 0.5)),
                'thickness': int(self.rng.integers(tr['new_line_min'], tr['new_line_max'] + 1)),
                'material': int(self.rng.integers(1, 3))
            }
            neighbor.append(new_line)

        else:  # remove
            # Remove a random non-spanning line (index 0 is the spanning deck line)
            idx = self.rng.integers(1, len(neighbor))
            neighbor.pop(idx)

        return neighbor

    def _neighbor_naca(self) -> Dict:
        """
        Generate NACA parametric neighbor.

        Perturb 1-2 random parameters with Gaussian noise scaled by temperature.
        """
        neighbor = self.current_solution.copy()

        t_ratio = self._temperature_ratio()
        sigma_scale = max(0.01, t_ratio)

        ranges = {
            'max_camber': (0.0, 0.09),
            'camber_position': (0.1, 0.9),
            'max_thickness': (0.05, 0.25),
            'chord_fraction': (0.3, 0.8),
            'center_y': (0.3, 0.7),
            'angle_of_attack': (-15.0, 15.0)
        }

        std_devs = {
            'max_camber': 0.01,
            'camber_position': 0.05,
            'max_thickness': 0.02,
            'chord_fraction': 0.05,
            'center_y': 0.05,
            'angle_of_attack': 2.0
        }

        # Perturb 1-2 random parameters
        keys = list(neighbor.keys())
        n_perturb = self.rng.integers(1, 3)
        perturb_keys = self.rng.choice(keys, size=n_perturb, replace=False)

        for key in perturb_keys:
            neighbor[key] += self.rng.normal(0, std_devs[key] * sigma_scale)
            neighbor[key] = np.clip(neighbor[key], ranges[key][0], ranges[key][1])

        return neighbor

    def _record_history(self, iteration: int, start_time: float, accepted: bool) -> None:
        """Record optimization history for this iteration."""
        if self.multi_objective:
            front_F = np.array([obj for _, obj in self.pareto_front]) if self.pareto_front else np.empty((0, 2))
            # Freeze the hypervolume reference at the first non-empty front so
            # HV values are comparable across iterations (a moving ref would
            # inflate HV whenever a worse-f2 design joins the archive).
            if self._hv_ref is None and len(front_F):
                self._hv_ref = np.array([0.0, float(front_F[:, 1].min()) - 1.0])
            ref = self._hv_ref if self._hv_ref is not None else np.array([0.0, -1.0])
            hv = mo.hypervolume_2d(front_F, ref)
            best_f1 = float(front_F[:, 0].max()) if len(front_F) else -1.0
            record = {
                'generation': iteration,
                'best_fitness': best_f1,
                'temperature': float(self.temperature) if self.temperature is not None else 0.0,
                'accepted': accepted,
                'pareto_size': len(self.pareto_front),
                'hypervolume_2d': hv,
                'pareto_front': [obj.tolist() for _, obj in self.pareto_front],
                'time_elapsed': time.time() - start_time,
            }
            self.history.append(record)
            return

        record = {
            'generation': iteration,
            'best_fitness': float(self.best_fitness),
            'current_fitness': float(self.current_fitness),
            'temperature': float(self.temperature) if self.temperature is not None else 0.0,
            'accepted': accepted,
            'time_elapsed': time.time() - start_time
        }
        self.history.append(record)

    def reset(self) -> None:
        """Reset optimizer to initial state."""
        super().reset()
        self.temperature = self.initial_temperature
        self.current_solution = None
        self.current_fitness = float('-inf')
        self.current_objectives = None
        self.pareto_front = []
        self._obj_ranges = np.array([1.0, 1.0])
        self._hv_ref = None
