"""
Bridge-to-fluid cross-simulation utilities.

Drops a bridge design directly into a fluid simulation of the same grid
dimensions. Any non-zero pixel in the design becomes a fluid obstacle.

The bridge is centered in the fluid domain by default so it sits as an
isolated obstacle in flow rather than pressed against the wind-tunnel wall.
For wind-stress analysis, the wind force field computed in fluid (centered)
coordinates is translated back to bridge coordinates via
`translate_field_to_bridge_coords` before being applied to the static solver,
which knows about the bridge's actual abutment and ground supports.

Pure functions with no Streamlit dependencies so they can be unit-tested in
isolation.
"""

from typing import Any

import numpy as np

from simulations.fluid_dynamics import FluidDynamicsSimulation

_BOUNDARY_BUFFER = 2


def evaluate_bridge(bridge_opt: Any, design: np.ndarray) -> tuple[bool, dict]:
    """Run the static bridge evaluation. Returns (is_valid, metrics)."""
    fitness = bridge_opt.evaluate(design)
    return fitness >= 0, bridge_opt.get_metrics()


def _center_obstacle(obstacle: np.ndarray, buffer: int = _BOUNDARY_BUFFER
                     ) -> tuple[np.ndarray, tuple[int, int]]:
    """Shift the obstacle so its bounding box is centered in the grid.

    Keeps a `buffer`-pixel margin from each wall. Empty obstacles are returned
    unchanged with a (0, 0) offset.

    Returns:
        (centered_obstacle, (dy, dx)) where (dy, dx) is the shift applied:
        a pixel originally at (y, x) is now at (y + dy, x + dx).
    """
    h, w = obstacle.shape
    rows = np.where(obstacle.any(axis=1))[0]
    cols = np.where(obstacle.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return obstacle, (0, 0)

    min_y, max_y = int(rows.min()), int(rows.max())
    min_x, max_x = int(cols.min()), int(cols.max())
    obj_h = max_y - min_y + 1
    obj_w = max_x - min_x + 1

    # Bbox can't fit with the requested buffer on every side. Return the
    # obstacle in place rather than raising on the slice assignment below
    # (the clamped destination would be shorter than the source).
    if obj_h > h - 2 * buffer or obj_w > w - 2 * buffer:
        return obstacle, (0, 0)

    target_y = (h - obj_h) // 2
    target_x = (w - obj_w) // 2
    target_y = max(buffer, min(target_y, h - buffer - obj_h))
    target_x = max(buffer, min(target_x, w - buffer - obj_w))

    centered = np.zeros_like(obstacle)
    centered[target_y:target_y + obj_h, target_x:target_x + obj_w] = (
        obstacle[min_y:max_y + 1, min_x:max_x + 1]
    )
    return centered, (target_y - min_y, target_x - min_x)


def translate_field_to_bridge_coords(field: np.ndarray,
                                     offset: tuple[int, int]) -> np.ndarray:
    """Inverse of the centering shift. Returns a copy of `field` (defined in
    fluid/centered coordinates) shifted so it aligns with the bridge's native
    coordinates.

    Slice-based (not np.roll) so values that would wrap across the grid edge
    are dropped rather than producing spurious forces at the opposite edge.
    """
    dy, dx = offset
    h, w = field.shape
    out = np.zeros_like(field)

    if dy >= 0:
        sy0, sy1 = dy, h
        dy0, dy1 = 0, h - dy
    else:
        sy0, sy1 = 0, h + dy
        dy0, dy1 = -dy, h

    if dx >= 0:
        sx0, sx1 = dx, w
        dx0, dx1 = 0, w - dx
    else:
        sx0, sx1 = 0, w + dx
        dx0, dx1 = -dx, w

    out[dy0:dy1, dx0:dx1] = field[sy0:sy1, sx0:sx1]
    return out


def run_cross_simulation(design: np.ndarray, reynolds: float, max_iter: int,
                         center: bool = True) -> dict:
    """Drop the bridge design into a fluid sim of matching dimensions.

    The obstacle bounding box is centered in the fluid domain by default so
    the bridge sits as an isolated obstacle in flow. The applied shift offset
    is returned in the result dict so callers can translate fluid-domain
    fields (e.g. wind forces) back to bridge coordinates with
    `translate_field_to_bridge_coords`.

    Args:
        design: Bridge pixel array (h, w). Any non-zero pixel is an obstacle.
        reynolds: Fluid Reynolds number.
        max_iter: LBM max iterations.
        center: If True (default), shift the bridge's bounding box toward the
            domain center (with a 2-pixel boundary buffer). If False, the
            bridge stays at its native position.

    Returns:
        Dict with the obstacle mask (in fluid coords), the centering `offset`
        (dy, dx) applied to the design, FluidDynamicsSimulation instance,
        fluid metrics, and echoed parameters.
    """
    fluid_h, fluid_w = design.shape
    obstacle = (design > 0).astype(np.int32)
    if center:
        obstacle, offset = _center_obstacle(obstacle)
    else:
        offset = (0, 0)

    sim = FluidDynamicsSimulation(
        grid_width=fluid_w,
        grid_height=fluid_h,
        reynolds_number=reynolds,
        max_iterations=max_iter,
    )
    sim.evaluate(obstacle)

    return {
        'obstacle': obstacle,
        'offset': offset,
        'simulation': sim,
        'fluid_metrics': sim.get_detailed_metrics(),
        'reynolds': float(reynolds),
        'grid': (int(fluid_w), int(fluid_h)),
        'centered': bool(center),
    }


def compute_wind_forces(sim: FluidDynamicsSimulation,
                        obstacle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel wind force on obstacle boundary cells from LBM pressure.

    For each obstacle cell, sum pressure contributions from each cardinal
    fluid neighbor. The fluid pressure on a face pushes the obstacle in the
    direction from the fluid neighbor toward the obstacle cell.

    Sign convention matches StaticSolver.solve_with_force_field:
    - fx positive = +x (rightward)
    - fy positive = +y (upward, since y=0 is the array bottom row)

    Args:
        sim: A converged FluidDynamicsSimulation.
        obstacle: 2D obstacle mask (any non-zero is obstacle).

    Returns:
        (fx_field, fy_field), both (ny, nx) float arrays.
    """
    p = sim.get_pressure_field()
    obs = obstacle > 0

    # Pressure at each cardinal neighbor, aligned to the home cell coordinates.
    # axis 0 is y (row), axis 1 is x (col). Shifting -1 along axis brings
    # values from index+1 down to index, etc.
    p_right = np.roll(p, -1, axis=1)
    p_left = np.roll(p, 1, axis=1)
    p_up = np.roll(p, -1, axis=0)
    p_down = np.roll(p, 1, axis=0)

    obs_right = np.roll(obs, -1, axis=1)
    obs_left = np.roll(obs, 1, axis=1)
    obs_up = np.roll(obs, -1, axis=0)
    obs_down = np.roll(obs, 1, axis=0)

    # np.roll wraps. Mark domain-edge "neighbors" as obstacle to exclude them
    # from the boundary-face count (no fluid force from outside the domain).
    obs_right[:, -1] = True
    obs_left[:, 0] = True
    obs_up[-1, :] = True
    obs_down[0, :] = True

    fx = np.zeros_like(p)
    fy = np.zeros_like(p)

    # Right neighbor fluid -> face normal points -x; push obstacle in -x.
    mask = obs & ~obs_right
    fx[mask] += -p_right[mask]
    # Left neighbor fluid -> push obstacle in +x.
    mask = obs & ~obs_left
    fx[mask] += p_left[mask]
    # Top (y+1) neighbor fluid -> push obstacle in -y (down).
    mask = obs & ~obs_up
    fy[mask] += -p_up[mask]
    # Bottom (y-1) neighbor fluid -> push obstacle in +y (up).
    mask = obs & ~obs_down
    fy[mask] += p_down[mask]

    return fx, fy


def evaluate_wind_stress(bridge_opt: Any, design: np.ndarray,
                         fx_field: np.ndarray, fy_field: np.ndarray) -> dict:
    """Evaluate bridge stress under per-pixel wind forces (plus self-weight).

    Sets up the bridge in its native static solver (with platforms, ground
    supports, per-pixel materials), factorizes, and applies the wind force
    field. Self-weight is included automatically by the solver.

    Args:
        bridge_opt: BridgeOptimizer with simulation already initialized.
        design: Bridge pixel array (ny, nx) with values 0/1/2.
        fx_field: x-component wind force per pixel (positive = +x).
        fy_field: y-component wind force per pixel (positive = +y).

    Returns:
        Dict with max_stress, max_stress_ratio, safety_margin, stress_field,
        displacement_x, displacement_y, survived (bool).
    """
    sim = bridge_opt.simulation
    solver = sim.solver

    E_field, sigma_yield_field = sim._build_material_fields(design)
    solver.set_structure(design, E_field=E_field, sigma_yield_field=sigma_yield_field)
    solver.set_supports(sim._get_all_supports(design))

    empty_field = np.zeros_like(design, dtype=float)
    failed_result = {
        'max_stress': float('inf'),
        'max_stress_ratio': float('inf'),
        'safety_margin': 0.0,
        'stress_field': empty_field.copy(),
        'displacement_x': empty_field.copy(),
        'displacement_y': empty_field.copy(),
        'survived': False,
    }

    if not solver.factorize():
        return failed_result

    survived = solver.solve_with_force_field(fx_field, fy_field)

    if solver.stress_field is None:
        return failed_result

    return {
        'max_stress': float(solver.max_stress),
        'max_stress_ratio': float(solver.max_stress_ratio),
        'safety_margin': float(max(0.0, 1.0 - solver.max_stress_ratio)),
        'stress_field': solver.get_stress_field().copy(),
        'displacement_x': solver.displacement_x.copy(),
        'displacement_y': solver.displacement_y.copy(),
        'survived': bool(survived),
    }
