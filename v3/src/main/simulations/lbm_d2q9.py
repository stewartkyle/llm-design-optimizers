"""
D2Q9 Lattice-Boltzmann Method implementation.
Core physics engine for 2D fluid dynamics simulation.
"""

import numpy as np
from typing import Tuple


class LBMSolver:
    """
    D2Q9 Lattice-Boltzmann solver with BGK collision operator.

    D2Q9 means 2 dimensions with 9 discrete velocities:
    - 1 rest velocity (0,0)
    - 4 cardinal directions (±1,0), (0,±1)
    - 4 diagonal directions (±1,±1)
    """

    def __init__(self, nx: int, ny: int, reynolds_number: float = 100.0,
                 inlet_velocity: float = 0.05):
        """
        Initialize the LBM solver.

        Args:
            nx: Grid width (number of cells in x-direction)
            ny: Grid height (number of cells in y-direction)
            reynolds_number: Target Reynolds number
            inlet_velocity: Inlet velocity in lattice units (should be < 0.1)
        """
        self.nx = nx
        self.ny = ny
        self.Re = reynolds_number
        self.u_inlet = inlet_velocity

        # D2Q9 velocity set
        # Velocities: rest, E, W, N, S, NE, NW, SW, SE
        self.c = np.array([
            [0, 0],   # 0: rest
            [1, 0],   # 1: East
            [-1, 0],  # 2: West
            [0, 1],   # 3: North
            [0, -1],  # 4: South
            [1, 1],   # 5: NE
            [-1, 1],  # 6: NW
            [-1, -1], # 7: SW
            [1, -1]   # 8: SE
        ], dtype=np.int32)

        # Weights for equilibrium distribution
        self.w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])

        # Opposite directions (for bounce-back)
        self.opposite = np.array([0, 2, 1, 4, 3, 7, 8, 5, 6], dtype=np.int32)

        # Lattice constants
        self.cs2 = 1/3  # Speed of sound squared
        self.cs = np.sqrt(self.cs2)

        # Characteristic length (for Reynolds number)
        self.L = ny  # Use channel height as characteristic length

        # Kinematic viscosity from Reynolds number
        self.nu = self.u_inlet * self.L / self.Re

        # Relaxation time (BGK parameter)
        self.tau = 0.5 + 3.0 * self.nu

        # Check stability
        if self.tau <= 0.5:
            raise ValueError(f"Relaxation time tau={self.tau} too small. Increase viscosity.")
        if self.tau > 2.0:
            print(f"Warning: Large relaxation time tau={self.tau} may cause instability")

        # Check Mach number
        self.Ma = self.u_inlet / self.cs
        if self.Ma > 0.1:
            print(f"Warning: Mach number {self.Ma:.3f} > 0.1. Compressibility effects may occur.")

        # Initialize distribution functions
        self.f = np.zeros((9, ny, nx))
        self.f_tmp = np.zeros_like(self.f)

        # Initialize macroscopic fields
        self.rho = np.ones((ny, nx))
        self.ux = np.zeros((ny, nx))
        self.uy = np.zeros((ny, nx))

        # Obstacle mask (0=fluid, 1=solid)
        self.obstacle = np.zeros((ny, nx), dtype=bool)

        # Initialize to equilibrium
        self._init_equilibrium()

    def _init_equilibrium(self) -> None:
        """Initialize distribution functions to equilibrium with zero velocity."""
        # Reset macroscopic fields to initial state
        self.rho = np.ones((self.ny, self.nx))
        self.ux = np.zeros((self.ny, self.nx))
        self.uy = np.zeros((self.ny, self.nx))

        # Initialize distributions to equilibrium (with u=0, this gives f_i = w_i * rho)
        self.f = self.w[:, np.newaxis, np.newaxis] * self.rho[np.newaxis, :, :]

        # Also reset temporary storage and force accumulators
        self.f_tmp = np.zeros_like(self.f)
        self._last_fx = 0.0
        self._last_fy = 0.0

    def equilibrium(self, rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
        """
        Calculate equilibrium distribution functions (vectorized).

        Args:
            rho: Density field
            ux: x-velocity field
            uy: y-velocity field

        Returns:
            Equilibrium distribution functions
        """
        u2 = ux**2 + uy**2

        # Compute c.u for all 9 directions simultaneously: shape (9, ny, nx)
        cu = (self.c[:, 0, np.newaxis, np.newaxis] * ux[np.newaxis, :, :] +
              self.c[:, 1, np.newaxis, np.newaxis] * uy[np.newaxis, :, :])

        # Weights broadcast: shape (9, 1, 1)
        w = self.w[:, np.newaxis, np.newaxis]

        f_eq = w * rho[np.newaxis, :, :] * (
            1.0 + 3.0 * cu + 4.5 * cu**2 - 1.5 * u2[np.newaxis, :, :]
        )

        return f_eq

    def update_macroscopic(self) -> None:
        """Calculate macroscopic quantities (density and velocity) from distributions."""
        self.rho = np.sum(self.f, axis=0)

        # Momentum
        momentum_x = np.sum(self.f * self.c[:, 0, np.newaxis, np.newaxis], axis=0)
        momentum_y = np.sum(self.f * self.c[:, 1, np.newaxis, np.newaxis], axis=0)

        # Velocity
        self.ux = momentum_x / self.rho
        self.uy = momentum_y / self.rho

        # Enforce no-slip at walls
        self.ux[0, :] = 0.0  # Bottom wall
        self.uy[0, :] = 0.0
        self.ux[-1, :] = 0.0  # Top wall
        self.uy[-1, :] = 0.0

        # Enforce zero velocity at obstacles
        self.ux[self.obstacle] = 0.0
        self.uy[self.obstacle] = 0.0

    def collision_step(self) -> None:
        """Perform BGK collision: f = f - (f - f_eq) / tau."""
        f_eq = self.equilibrium(self.rho, self.ux, self.uy)
        self.f -= (self.f - f_eq) / self.tau

    def streaming_step(self) -> None:
        """Stream distributions to neighboring cells using direct slicing.

        Each direction shifts f[i] by (cx, cy). Boundary cells retain their
        pre-streaming values (overwritten by BCs immediately after).
        """
        # Copy f to f_tmp first so boundary cells keep valid (non-zero) values.
        # Interior cells are then overwritten with correctly shifted values.
        np.copyto(self.f_tmp, self.f)
        f, ft = self.f, self.f_tmp

        # 1: East cx=+1, cy=0
        ft[1, :, 1:] = f[1, :, :-1]
        # 2: West cx=-1, cy=0
        ft[2, :, :-1] = f[2, :, 1:]
        # 3: North cx=0, cy=+1
        ft[3, 1:, :] = f[3, :-1, :]
        # 4: South cx=0, cy=-1
        ft[4, :-1, :] = f[4, 1:, :]
        # 5: NE cx=+1, cy=+1
        ft[5, 1:, 1:] = f[5, :-1, :-1]
        # 6: NW cx=-1, cy=+1
        ft[6, 1:, :-1] = f[6, :-1, 1:]
        # 7: SW cx=-1, cy=-1
        ft[7, :-1, :-1] = f[7, 1:, 1:]
        # 8: SE cx=+1, cy=-1
        ft[8, :-1, 1:] = f[8, 1:, :-1]

        np.copyto(self.f, self.f_tmp)

    def apply_bounce_back(self) -> None:
        """Apply bounce-back boundary condition on obstacles (vectorized)."""
        # Bounce back all 9 directions at once using fancy indexing
        self.f[:, self.obstacle] = self.f_tmp[self.opposite][:, self.obstacle]

    def apply_inlet_bc(self) -> None:
        """Apply Zou-He velocity boundary condition at inlet (x=0)."""
        # Set inlet velocity (exclude walls)
        self.ux[1:-1, 0] = self.u_inlet  # Only set velocity for non-wall nodes
        self.uy[1:-1, 0] = 0.0

        # Calculate density from known distributions (exclude walls)
        rho_inlet = (self.f[0, 1:-1, 0] + self.f[3, 1:-1, 0] + self.f[4, 1:-1, 0] +
                     2 * (self.f[2, 1:-1, 0] + self.f[6, 1:-1, 0] + self.f[7, 1:-1, 0])) / (1 - self.u_inlet)
        self.rho[1:-1, 0] = rho_inlet

        # Set unknown distributions using Zou-He (exclude walls)
        self.f[1, 1:-1, 0] = self.f[2, 1:-1, 0] + 2/3 * rho_inlet * self.u_inlet
        self.f[5, 1:-1, 0] = self.f[7, 1:-1, 0] - 0.5 * (self.f[3, 1:-1, 0] - self.f[4, 1:-1, 0]) + \
                             1/6 * rho_inlet * self.u_inlet
        self.f[8, 1:-1, 0] = self.f[6, 1:-1, 0] + 0.5 * (self.f[3, 1:-1, 0] - self.f[4, 1:-1, 0]) + \
                             1/6 * rho_inlet * self.u_inlet

    def apply_outlet_bc(self) -> None:
        """Apply Zou-He pressure outlet boundary condition at x=nx-1."""
        # Set target density at outlet (pressure outlet with rho=1)
        rho_outlet = 1.0

        # Calculate velocity from known distributions (exclude walls)
        ux_outlet = -1.0 + (self.f[0, 1:-1, -1] + self.f[3, 1:-1, -1] + self.f[4, 1:-1, -1] +
                            2 * (self.f[1, 1:-1, -1] + self.f[5, 1:-1, -1] + self.f[8, 1:-1, -1])) / rho_outlet

        self.rho[1:-1, -1] = rho_outlet
        self.ux[1:-1, -1] = ux_outlet
        self.uy[1:-1, -1] = 0.0

        # Set unknown distributions (west-going: f2, f6, f7)
        self.f[2, 1:-1, -1] = self.f[1, 1:-1, -1] - 2/3 * rho_outlet * ux_outlet
        self.f[6, 1:-1, -1] = self.f[8, 1:-1, -1] - 0.5 * (self.f[3, 1:-1, -1] - self.f[4, 1:-1, -1]) - \
                              1/6 * rho_outlet * ux_outlet
        self.f[7, 1:-1, -1] = self.f[5, 1:-1, -1] + 0.5 * (self.f[3, 1:-1, -1] - self.f[4, 1:-1, -1]) - \
                              1/6 * rho_outlet * ux_outlet

    def apply_wall_bc(self) -> None:
        """Apply bounce-back at top and bottom walls."""
        # Bottom wall (y=0): incoming f[3,5,6] ← outgoing f[opposite]
        # opposite[3]=4, opposite[5]=7, opposite[6]=8
        self.f[[3, 5, 6], 0, :] = self.f[[4, 7, 8], 0, :]

        # Top wall (y=ny-1): incoming f[4,7,8] ← outgoing f[opposite]
        # opposite[4]=3, opposite[7]=5, opposite[8]=6
        self.f[[4, 7, 8], -1, :] = self.f[[3, 5, 6], -1, :]

    def set_obstacle(self, obstacle_mask: np.ndarray) -> None:
        """
        Set obstacle positions in the domain.

        Args:
            obstacle_mask: Boolean array where True indicates obstacle
        """
        self.obstacle = obstacle_mask.astype(bool)

    def step(self) -> None:
        """Perform one LBM time step."""
        # 1. Collision
        self.collision_step()

        # 2. Streaming
        self.streaming_step()

        # 3. Compute force BEFORE bounce-back (distributions streaming into solid)
        self._compute_force_from_streaming()

        # 4. Boundary conditions (order matters!)
        self.apply_bounce_back()  # Obstacles first
        self.apply_inlet_bc()     # Then inlet
        self.apply_outlet_bc()    # Then outlet
        self.apply_wall_bc()      # Walls last to enforce no-slip

        # 5. Update macroscopic quantities
        self.update_macroscopic()

    def _compute_force_from_streaming(self) -> None:
        """
        Compute force on obstacle using momentum exchange method.

        Standard momentum exchange: F = 2 * Σ c_i * f_i
        where f_i are distributions streaming into solid from fluid.

        All 8 non-rest directions are processed in a single vectorized pass.
        """
        obs_y, obs_x = np.where(self.obstacle)
        if len(obs_y) == 0:
            self._last_fx = 0.0
            self._last_fy = 0.0
            return

        # Velocity components for directions 1-8: shape (8,)
        cx = self.c[1:, 0]
        cy = self.c[1:, 1]

        # Source cells for all 8 directions: shape (8, n_obs)
        source_y = obs_y[np.newaxis, :] - cy[:, np.newaxis]
        source_x = obs_x[np.newaxis, :] - cx[:, np.newaxis]

        # In-bounds mask: (8, n_obs)
        in_bounds = ((source_x >= 0) & (source_x < self.nx) &
                     (source_y >= 0) & (source_y < self.ny))

        # Clamp to valid range for safe indexing (out-of-bounds masked out below)
        sy = np.clip(source_y, 0, self.ny - 1)
        sx = np.clip(source_x, 0, self.nx - 1)

        # Source must be fluid (not obstacle): (8, n_obs)
        is_fluid = ~self.obstacle[sy, sx]

        # Combined valid mask
        mask = in_bounds & is_fluid

        # Gather f_tmp values for all directions at once: (8, n_obs)
        dir_idx = np.arange(1, 9)[:, np.newaxis]  # (8, 1)
        f_vals = self.f_tmp[dir_idx, sy, sx]       # (8, n_obs)
        f_vals *= mask  # zero out invalid entries

        # Sum force contributions per direction, then dot with velocity
        f_per_dir = np.sum(f_vals, axis=1)  # (8,)
        self._last_fx = float(2.0 * np.dot(cx, f_per_dir))
        self._last_fy = float(2.0 * np.dot(cy, f_per_dir))

    def calculate_forces(self) -> Tuple[float, float]:
        """
        Return forces computed during last step() call.

        Forces are computed from momentum exchange method:
        F = 2 * Σ c_α * f_α
        where f_α are distributions streaming into the obstacle.

        Returns:
            fx: Force in x-direction (positive = rightward)
            fy: Force in y-direction (positive = upward)
        """
        return getattr(self, '_last_fx', 0.0), getattr(self, '_last_fy', 0.0)