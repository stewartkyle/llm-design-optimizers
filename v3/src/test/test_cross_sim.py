"""
Tests for bridge-to-fluid cross-simulation utilities.

Validates that a bridge design can be evaluated for static load capacity and
then dropped directly into a fluid simulation as an obstacle.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from simulations.bridge_optimizer import BridgeOptimizer
from simulations.static_solver import StaticSolver
from ui.cross_sim import (
    evaluate_bridge,
    run_cross_simulation,
    compute_wind_forces,
    evaluate_wind_stress,
    translate_field_to_bridge_coords,
    _center_obstacle,
)


def _make_simple_bridge(grid_w=64, grid_h=32):
    """Construct a minimal valid bridge: thick deck + central pier to ground."""
    opt = BridgeOptimizer(grid_width=grid_w, grid_height=grid_h)
    design = np.zeros((grid_h, grid_w), dtype=np.int32)
    dy = opt.simulation.deck_level
    design[dy - 2:dy + 1, opt.gap_start_x:opt.gap_end_x] = 1
    mid = (opt.gap_start_x + opt.gap_end_x) // 2
    design[0:dy, mid - 1:mid + 2] = 1
    return opt, design


class TestEvaluateBridge:
    """Static-evaluation wrapper used to validate designs before fluid sim."""

    def test_invalid_design_returns_false(self):
        opt = BridgeOptimizer(grid_width=32, grid_height=16)
        empty = np.zeros((16, 32), dtype=np.int32)
        is_valid, metrics = evaluate_bridge(opt, empty)
        assert is_valid is False
        assert metrics.get('valid') is False

    def test_valid_design_returns_true(self):
        opt, design = _make_simple_bridge(grid_w=64, grid_h=32)
        is_valid, metrics = evaluate_bridge(opt, design)
        assert is_valid is True
        assert metrics.get('max_load', 0) > 0


class TestRunCrossSimulation:
    """Drop the bridge design directly into the fluid sim."""

    def test_returns_finite_metrics(self):
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=200)

        metrics = result['fluid_metrics']
        assert np.isfinite(metrics['drag_force'])
        assert np.isfinite(metrics['lift_force'])
        assert metrics['drag_force'] > 0  # non-empty obstacle in flow produces drag

    def test_obstacle_centered_by_default(self):
        """Default mode centers the bridge bbox in the fluid domain so it sits
        as an isolated obstacle in flow rather than touching the wall."""
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=100)
        obstacle = result['obstacle']
        rows = np.where(obstacle.any(axis=1))[0]
        cols = np.where(obstacle.any(axis=0))[0]
        cy = 0.5 * (int(rows.min()) + int(rows.max()))
        cx = 0.5 * (int(cols.min()) + int(cols.max()))
        assert abs(cy - obstacle.shape[0] / 2) <= 1.0
        assert abs(cx - obstacle.shape[1] / 2) <= 1.0
        assert result['centered'] is True
        # Offset should be reported and non-trivial for a bridge starting at y=0
        assert result['offset'][0] > 0

    def test_obstacle_in_place_when_disabled(self):
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=100,
                                      center=False)
        assert np.array_equal(result['obstacle'], (design > 0).astype(np.int32))
        assert result['centered'] is False
        assert result['offset'] == (0, 0)

    def test_translate_field_to_bridge_coords_undoes_offset(self):
        """A field placed at the centered position should land at the bridge
        position after translation."""
        h, w = 10, 16
        field = np.zeros((h, w))
        field[5, 8] = 1.5  # nonzero at the centered location
        out = translate_field_to_bridge_coords(field, offset=(3, 5))
        assert out[5 - 3, 8 - 5] == 1.5
        # Outside the destination position: zero (no wrap-around)
        out[5 - 3, 8 - 5] = 0
        assert np.all(out == 0)

    def test_obstacle_preserves_material_count(self):
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=100)
        assert int(result['obstacle'].sum()) == int(np.sum(design > 0))

    def test_grid_matches_design_shape(self):
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=100)
        assert result['grid'] == (64, 32)
        assert result['obstacle'].shape == design.shape


class TestComputeWindForces:
    """Per-pixel wind force computation from LBM pressure field."""

    def test_only_obstacle_cells_have_force(self):
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=200)
        fx, fy = compute_wind_forces(result['simulation'], result['obstacle'])

        # Force must be zero everywhere the obstacle isn't.
        non_obstacle = result['obstacle'] == 0
        assert np.all(fx[non_obstacle] == 0)
        assert np.all(fy[non_obstacle] == 0)

    def test_pressure_gradient_produces_drag(self):
        """Synthetic test: high pressure on left, low on right -> +x drag.

        Bypasses LBM convergence concerns by directly synthesizing a pressure
        field with a controlled left-right gradient.
        """
        from types import SimpleNamespace
        ny, nx = 16, 32
        # Make a single-pixel obstacle in the center
        obstacle = np.zeros((ny, nx), dtype=np.int32)
        obstacle[ny // 2, nx // 2] = 1

        # Linear pressure gradient: high on left, low on right
        x = np.arange(nx)
        p = np.broadcast_to((1.0 - x / nx)[None, :], (ny, nx)).copy()

        fake_sim = SimpleNamespace(get_pressure_field=lambda: p)
        fx, fy = compute_wind_forces(fake_sim, obstacle)

        # The single obstacle cell has fluid on all 4 sides.
        # Net fx = p_left + (-p_right) = p[c-1] - p[c+1] > 0 with our gradient.
        assert fx.sum() > 0
        # y-gradient is zero so net fy is zero
        assert abs(fy.sum()) < 1e-12

    def test_vertical_pressure_gradient_produces_lift(self):
        """Mirror of the drag test for the y axis: high pressure at the
        bottom (row 0), low at the top should yield +y net force, locking
        in the y-up sign convention.
        """
        from types import SimpleNamespace
        ny, nx = 16, 32
        obstacle = np.zeros((ny, nx), dtype=np.int32)
        obstacle[ny // 2, nx // 2] = 1

        # Linear pressure gradient: high at bottom (row 0), low at top
        y = np.arange(ny)
        p = np.broadcast_to((1.0 - y / ny)[:, None], (ny, nx)).copy()

        fake_sim = SimpleNamespace(get_pressure_field=lambda: p)
        fx, fy = compute_wind_forces(fake_sim, obstacle)

        # Net fy = p_down + (-p_up) = p[r-1] - p[r+1] > 0 with our gradient.
        assert fy.sum() > 0
        # x-gradient is zero so net fx is zero
        assert abs(fx.sum()) < 1e-12


class TestCenterObstacle:
    """Edge cases for the centering helper that don't fit cleanly through
    the full run_cross_simulation pipeline."""

    def test_oversized_bbox_left_in_place(self):
        """An obstacle whose bbox can't fit with the requested buffer must
        be returned unchanged with offset (0, 0) instead of raising."""
        h, w = 16, 32
        obstacle = np.zeros((h, w), dtype=np.int32)
        # Bbox spans the full grid, well above the buffer threshold.
        obstacle[0, 0] = 1
        obstacle[h - 1, w - 1] = 1

        out, offset = _center_obstacle(obstacle)
        assert offset == (0, 0)
        assert np.array_equal(out, obstacle)

    def test_just_fits_buffer_centers(self):
        """Boundary case: bbox of exactly h - 2*buffer / w - 2*buffer should
        still center, not be caught by the oversize bail."""
        h, w = 16, 32
        buffer = 2
        obstacle = np.zeros((h, w), dtype=np.int32)
        # Place the bbox in the upper-left corner so centering must shift it.
        obj_h = h - 2 * buffer
        obj_w = w - 2 * buffer
        obstacle[0:obj_h, 0:obj_w] = 1

        out, offset = _center_obstacle(obstacle, buffer=buffer)
        assert offset == (buffer, buffer)
        assert out[buffer, buffer] == 1
        assert out[buffer + obj_h - 1, buffer + obj_w - 1] == 1
        # Original positions are now empty.
        assert out[0, 0] == 0


class TestEvaluateWindStress:
    """Bridge stress under wind loading."""

    def test_returns_finite_metrics(self):
        opt, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=200)
        fx_fluid, fy_fluid = compute_wind_forces(result['simulation'], result['obstacle'])
        fx = translate_field_to_bridge_coords(fx_fluid, result['offset'])
        fy = translate_field_to_bridge_coords(fy_fluid, result['offset'])
        ws = evaluate_wind_stress(opt, design, fx, fy)

        assert np.isfinite(ws['max_stress'])
        assert ws['stress_field'].shape == design.shape
        assert 0.0 <= ws['safety_margin'] <= 1.0

    def test_higher_reynolds_higher_wind_force_magnitude(self):
        """Stronger wind -> larger wind force magnitudes on the bridge.

        Stress at typical bridge densities is dominated by self-weight, so we
        check the wind-force magnitude directly instead of the combined stress.
        """
        _, design = _make_simple_bridge(grid_w=64, grid_h=32)
        magnitudes = []
        for re in (30.0, 100.0):
            r = run_cross_simulation(design=design, reynolds=re, max_iter=600)
            fx, fy = compute_wind_forces(r['simulation'], r['obstacle'])
            magnitudes.append(np.sqrt(fx**2 + fy**2).sum())
        # Higher Re means higher inlet velocity squared scaling; force should grow.
        assert magnitudes[1] > magnitudes[0]

    def test_translated_forces_align_with_bridge_pixels(self):
        """After translating fluid-coord forces back to bridge coords, nonzero
        forces should fall on (or adjacent to) bridge material pixels."""
        opt, design = _make_simple_bridge(grid_w=64, grid_h=32)
        result = run_cross_simulation(design=design, reynolds=50.0, max_iter=200)
        fx_fluid, fy_fluid = compute_wind_forces(result['simulation'], result['obstacle'])
        fx = translate_field_to_bridge_coords(fx_fluid, result['offset'])
        fy = translate_field_to_bridge_coords(fy_fluid, result['offset'])

        # Forces are at obstacle boundary cells, which after translation should
        # land on bridge pixels (not far away).
        force_mag = np.abs(fx) + np.abs(fy)
        bridge_mask = design > 0
        # Most of the force magnitude should be at bridge pixels.
        on_bridge = force_mag[bridge_mask].sum()
        total = force_mag.sum()
        assert total > 0
        assert on_bridge / total > 0.9


class TestSolveWithForceField:
    """StaticSolver.solve_with_force_field invariants."""

    def test_zero_field_matches_zero_point_load(self):
        """With zero external forces, solve_with_force_field equals solve_fast(magnitude=0)."""
        ny, nx = 8, 16
        solver = StaticSolver(nx=nx, ny=ny, density=0.0, include_self_weight=False)
        structure = np.zeros((ny, nx), dtype=np.int32)
        structure[2:5, 2:14] = 1
        solver.set_structure(structure)
        solver.set_supports([(2, 2), (2, 13), (3, 2), (3, 13)])
        assert solver.factorize()

        solver.solve_fast(load_y=4, load_x=8, magnitude=0.0)
        stress_pt = solver.get_stress_field().copy()

        zero_x = np.zeros((ny, nx))
        zero_y = np.zeros((ny, nx))
        solver.solve_with_force_field(zero_x, zero_y)
        stress_ff = solver.get_stress_field().copy()

        assert np.allclose(stress_pt, stress_ff, atol=1e-9)

    def test_symmetric_field_produces_symmetric_stress(self):
        """A horizontally-symmetric force field on a horizontally-symmetric
        structure must produce a horizontally-symmetric stress field."""
        ny, nx = 12, 24
        solver = StaticSolver(nx=nx, ny=ny, density=0.0, include_self_weight=False)
        structure = np.zeros((ny, nx), dtype=np.int32)
        structure[3:7, 2:22] = 1
        solver.set_structure(structure)
        # Symmetric supports at both ends
        solver.set_supports([(3, 2), (4, 2), (5, 2), (6, 2),
                             (3, 21), (4, 21), (5, 21), (6, 21)])
        assert solver.factorize()

        # Symmetric downward force at the center of the beam
        fx = np.zeros((ny, nx))
        fy = np.zeros((ny, nx))
        fy[3:7, 11:13] = -0.5  # downward (positive-y is up; -y means down)
        solver.solve_with_force_field(fx, fy)

        stress = solver.get_stress_field()
        # Compare each row's stress to its mirror
        flipped = stress[:, ::-1]
        assert np.allclose(stress, flipped, atol=1e-6)
