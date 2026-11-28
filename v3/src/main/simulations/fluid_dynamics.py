"""
Fluid dynamics simulation using Lattice-Boltzmann method.
Simulates 2D incompressible flow around obstacles for lift/drag calculation.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional, Any, Tuple
from .base_simulation import BaseSimulation
from .lbm_d2q9 import LBMSolver


class FluidDynamicsSimulation(BaseSimulation):
    """
    2D fluid dynamics simulation for wing optimization.

    Uses Lattice-Boltzmann D2Q9 method to simulate incompressible flow
    and calculate lift/drag forces on obstacles.
    """

    def __init__(self, grid_width: int, grid_height: int,
                 reynolds_number: float = 100.0,
                 inlet_velocity: float = 0.05,
                 max_iterations: int = 10000,
                 convergence_tolerance: float = 1e-4,
                 stationarity_tolerance: float = 0.05):
        """
        Initialize fluid dynamics simulation.

        Args:
            grid_width: Number of cells in x-direction
            grid_height: Number of cells in y-direction
            reynolds_number: Target Reynolds number
            inlet_velocity: Inlet velocity in lattice units
            max_iterations: Maximum number of LBM iterations
            convergence_tolerance: Steady-state criterion (instantaneous force std)
            stationarity_tolerance: Max relative gap between the trailing window's
                first- and second-half force means for the time-averaged force to
                count as a stationary (trustworthy) measurement of unsteady flow
        """
        super().__init__(grid_width, grid_height)

        self.Re = reynolds_number
        self.u_inlet = inlet_velocity
        self.max_iterations = max_iterations
        self.convergence_tolerance = convergence_tolerance
        self.stationarity_tolerance = stationarity_tolerance

        # Initialize LBM solver
        self.solver = LBMSolver(grid_width, grid_height, reynolds_number, inlet_velocity)

        # Forces sampled along the run -> time-averaged + checked for stationarity.
        self.force_history = []
        self.converged = False
        self.force_stationary = False
        self.drag_cv = float('inf')
        self.iterations_run = 0

        # Physics quantities
        self.lift_force = 0.0
        self.drag_force = 0.0
        self.lift_coefficient = 0.0
        self.drag_coefficient = 0.0
        self.lift_to_drag_ratio = 0.0

    def evaluate(self, pixel_array: np.ndarray) -> float:
        """
        Evaluate wing design by running fluid simulation.

        Args:
            pixel_array: 2D array where 1 indicates wing material, 0 is fluid

        Returns:
            Lift force (fitness value)
        """
        # Validate input
        self.validate_pixel_array(pixel_array)

        # Store current solution
        self.current_solution = pixel_array.copy()

        # Set obstacle in solver
        self.solver.set_obstacle(pixel_array.astype(bool))

        # Reset simulation
        self.solver._init_equilibrium()
        self.force_history = []
        self.converged = False
        self.iterations_run = 0

        # Most wings at Re~100 shed vortices, so the flow never reaches a true
        # steady state and the instantaneous force is unreliable. We run a fixed
        # number of iterations, sampling forces along the way, then report the
        # time-average over a trailing window (past the initial transient): the
        # cycle-mean for unsteady flow, the steady value for steady flow. A cheap
        # steady-state check still lets a genuinely steady solve stop early (e.g.
        # validation cases) so the test suite stays fast.
        sample_interval = max(1, self.max_iterations // 200)
        conv_window = max(2, 1000 // sample_interval)  # ~1000-iteration window
        iteration = 0
        for iteration in range(self.max_iterations):
            self.solver.step()
            if iteration % sample_interval == 0:
                self.force_history.append(self.solver.calculate_forces())
                if len(self.force_history) >= conv_window:
                    recent = np.asarray(self.force_history[-conv_window:], dtype=float)
                    mean_fx, mean_fy = recent[:, 0].mean(), recent[:, 1].mean()
                    fx_thr = max(abs(mean_fx) * self.convergence_tolerance, 1e-8)
                    fy_thr = max(abs(mean_fy) * self.convergence_tolerance, 1e-8)
                    if recent[:, 0].std() < fx_thr and recent[:, 1].std() < fy_thr:
                        self.converged = True
                        break
        self.iterations_run = iteration + 1

        # Time-average forces over the trailing half of the sampled history. For a
        # steady (early-stopped) solve this equals the steady value; for periodic
        # shedding it is the cycle-mean -- the physically meaningful force, whose
        # mean drag is positive (resolving the spurious negative-drag snapshots
        # the old final-snapshot reading produced).
        mean_fx, mean_fy, windowed_stable, drag_cv = self._averaged_forces()
        self.drag_force = mean_fx   # streamwise (drag)
        self.lift_force = mean_fy   # transverse (lift)
        # force_stationary is the trustworthiness flag for the time-averaged
        # force: a genuinely steady (early-exit) solve, or unsteady flow whose
        # windowed mean has settled, both count. 'converged' keeps its literal
        # meaning (a true steady state was detected) so the two stay distinct.
        self.force_stationary = bool(self.converged or windowed_stable)
        self.drag_cv = drag_cv

        # Calculate coefficients (normalized by dynamic pressure and area)
        obstacle_area = np.sum(pixel_array)
        if obstacle_area > 0:
            # Dynamic pressure: 0.5 * rho * U^2 (rho ≈ 1 in lattice units)
            q = 0.5 * self.u_inlet**2
            self.lift_coefficient = self.lift_force / (q * obstacle_area)
            self.drag_coefficient = self.drag_force / (q * obstacle_area)
        else:
            self.lift_coefficient = 0.0
            self.drag_coefficient = 0.0

        # Lift-to-drag ratio (glide ratio) is the single-objective fitness.
        # Raw lift alone is a degenerate objective: it grows with angle of
        # attack, camber, and area right up to stall, so maximizing it rewards
        # large, draggy bluff bodies. L/D instead rewards generating lift
        # efficiently. Lift and drag remain available individually in
        # detailed_metrics and as the (lift, drag) Pareto pair (see
        # optimizers/multi_objective.WingLiftDragEvaluator).
        self.lift_to_drag_ratio = self._lift_to_drag(self.lift_force, self.drag_force)
        self.current_fitness = self.lift_to_drag_ratio

        # Update detailed metrics
        self._update_metrics()

        return self.current_fitness

    @staticmethod
    def _lift_to_drag(lift: float, drag: float) -> float:
        """Lift-to-drag ratio, guarding only against a near-zero MAGNITUDE drag.

        The guard tests ``abs(drag)``, not ``drag``: drag can come out negative
        (e.g. an unconverged solve, or a coarse-grid / thrust-like force
        artifact), and in that case we still want the correctly-signed ratio
        rather than silently zeroing it. Only a genuinely near-zero |drag|
        (where the ratio is undefined) falls back to 0.0.
        """
        return lift / drag if abs(drag) > 1e-10 else 0.0

    def _averaged_forces(self):
        """Mean (drag, lift) over the trailing half of the sampled force history,
        with a stationarity flag and a coefficient-of-variation noise measure.

        Returns (drag, lift, stationary, cv). ``stationary`` is True when the
        trailing window's first- and second-half means agree within
        ``stationarity_tolerance`` -- i.e. the time-averaged force has settled
        even if the instantaneous force still oscillates (periodic shedding).
        Falls back to the final sample when too few samples exist (very short runs).
        """
        hist = np.asarray(self.force_history, dtype=float)
        if len(hist) < 4:
            fx, fy = (hist[-1] if len(hist) else self.solver.calculate_forces())
            return float(fx), float(fy), False, float('inf')
        window = hist[len(hist) // 2:]              # trailing 50% (drop transient)
        mean_fx = float(window[:, 0].mean())
        mean_fy = float(window[:, 1].mean())
        half = len(window) // 2
        first, second = window[:half], window[half:]
        # Normalize BOTH half-window gaps by one robust force scale (the larger
        # of |mean drag|, |mean lift|), so a near-zero mean lift -- legitimate for
        # a near-symmetric design -- cannot inflate the relative lift gap and
        # spuriously veto stationarity. Drag is the always-positive O(1) anchor.
        scale = max(abs(mean_fx), abs(mean_fy)) + 1e-9
        gap_x = abs(second[:, 0].mean() - first[:, 0].mean()) / scale
        gap_y = abs(second[:, 1].mean() - first[:, 1].mean()) / scale
        stable = bool(gap_x < self.stationarity_tolerance
                      and gap_y < self.stationarity_tolerance)
        # Drag coefficient of variation over the window (unsteadiness diagnostic).
        drag_cv = float(window[:, 0].std() / (abs(mean_fx) + 1e-12))
        return mean_fx, mean_fy, stable, drag_cv

    def _update_metrics(self) -> None:
        """Update detailed metrics dictionary."""
        self.detailed_metrics = {
            'lift_force': self.lift_force,
            'drag_force': self.drag_force,
            'lift_coefficient': self.lift_coefficient,
            'drag_coefficient': self.drag_coefficient,
            'lift_to_drag_ratio': self.lift_to_drag_ratio,
            'reynolds_number': self.Re,
            'converged': self.converged,
            'force_stationary': self.force_stationary,
            'drag_cv': self.drag_cv,
            'iterations': self.iterations_run,
            'obstacle_pixels': np.sum(self.current_solution) if self.current_solution is not None else 0,
            'mean_velocity': np.mean(np.sqrt(self.solver.ux**2 + self.solver.uy**2))
        }

    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Return detailed metrics from last evaluation."""
        return self.detailed_metrics.copy()

    def visualize(self, show: bool = True) -> Optional[Any]:
        """
        Visualize current flow field and obstacle.

        Args:
            show: If True, display immediately

        Returns:
            Matplotlib figure object
        """
        if self.current_solution is None:
            print("No solution to visualize. Run evaluate() first.")
            return None

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Velocity magnitude
        velocity_mag = np.sqrt(self.solver.ux**2 + self.solver.uy**2)
        ax = axes[0, 0]
        im = ax.imshow(velocity_mag, cmap='viridis', origin='lower', aspect='equal')
        ax.contour(self.solver.obstacle, levels=[0.5], colors='white', linewidths=2)
        ax.set_title(f'Velocity Magnitude (Re={self.Re:.0f})')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        plt.colorbar(im, ax=ax)

        # Vorticity
        ax = axes[0, 1]
        # Calculate vorticity: ω = ∂v/∂x - ∂u/∂y
        vorticity = np.gradient(self.solver.uy, axis=1) - np.gradient(self.solver.ux, axis=0)
        vort_max = np.percentile(np.abs(vorticity), 99)
        im = ax.imshow(vorticity, cmap='RdBu_r', origin='lower', aspect='equal',
                      vmin=-vort_max, vmax=vort_max)
        ax.contour(self.solver.obstacle, levels=[0.5], colors='black', linewidths=2)
        ax.set_title('Vorticity')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        plt.colorbar(im, ax=ax)

        # Pressure field
        ax = axes[1, 0]
        # Approximate pressure from density (p = cs^2 * ρ)
        pressure = self.solver.cs2 * self.solver.rho
        im = ax.imshow(pressure, cmap='coolwarm', origin='lower', aspect='equal')
        ax.contour(self.solver.obstacle, levels=[0.5], colors='black', linewidths=2)
        ax.set_title('Pressure Field')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        plt.colorbar(im, ax=ax)

        # Streamlines
        ax = axes[1, 1]
        Y, X = np.mgrid[0:self.grid_height:4, 0:self.grid_width:4]
        ax.streamplot(X, Y, self.solver.ux[::4, ::4], self.solver.uy[::4, ::4],
                     density=1.5, color='blue', linewidth=1)
        ax.contourf(self.solver.obstacle, levels=[0.5, 1], colors='gray', alpha=0.8)
        ax.set_title(f'Streamlines (L={self.lift_force:.3f}, D={self.drag_force:.3f})')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')

        fig.suptitle(f'Fluid Dynamics Simulation - Lift/Drag = {self.lift_to_drag_ratio:.2f}')
        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def get_velocity_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the current velocity field.

        Returns:
            ux: x-component of velocity
            uy: y-component of velocity
        """
        return self.solver.ux.copy(), self.solver.uy.copy()

    def get_pressure_field(self) -> np.ndarray:
        """
        Get the current pressure field.

        Returns:
            Pressure field (approximated from density)
        """
        return self.solver.cs2 * self.solver.rho