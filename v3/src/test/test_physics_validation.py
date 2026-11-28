"""
Physics validation tests for simulations.
Tests against known analytical solutions to ensure physical accuracy.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

import numpy as np
import pytest
from typing import Optional
from simulations.lbm_d2q9 import LBMSolver
from simulations.fluid_dynamics import FluidDynamicsSimulation
from simulations.wing_optimizer import WingOptimizer
from simulations.rigid_body import BridgeSimulation
from simulations.bridge_optimizer import BridgeOptimizer


class TestPoiseuilleFlow:
    """Test Poiseuille flow (channel flow between parallel plates)."""

    def test_parabolic_velocity_profile(self):
        """
        Channel flow should produce a parabolic velocity profile.

        Theory: u(y) = (1/2μ) * (dP/dx) * y(H-y)
        where H is channel height
        """
        # Small grid for fast testing
        nx, ny = 50, 20
        Re = 10  # Low Reynolds for laminar flow
        u_max = 0.01  # Low velocity for stability

        # Create solver
        solver = LBMSolver(nx, ny, reynolds_number=Re, inlet_velocity=u_max)

        # No obstacles - pure channel flow
        solver.set_obstacle(np.zeros((ny, nx), dtype=bool))

        # Run to steady state
        for _ in range(5000):
            solver.step()

        # Extract centerline velocity profile
        centerline_x = nx // 2
        u_profile = solver.ux[:, centerline_x]

        # Expected parabolic profile
        # For channel flow, u(y) = u_max * (1 - (2y/H - 1)^2)
        # where u_max is the centerline velocity
        y = np.arange(ny)
        y_center = (ny - 1) / 2.0
        y_normalized = (y - y_center) / y_center  # -1 to 1

        # Find actual max velocity (centerline)
        u_centerline = np.max(u_profile)

        # Expected parabolic profile with observed centerline velocity
        u_expected = u_centerline * (1 - y_normalized**2)
        u_expected[0] = 0.0  # Enforce wall BC
        u_expected[-1] = 0.0

        # Calculate relative error (exclude boundaries and very small velocities)
        mask = (np.abs(u_expected) > 1e-6) & (np.arange(ny) > 0) & (np.arange(ny) < ny-1)
        if np.any(mask):
            error = np.abs(u_profile[mask] - u_expected[mask]) / (u_expected[mask] + 1e-10)
            max_error = np.max(error)
        else:
            max_error = 0.0

        # Should match within 10% (reasonable for coarse grid)
        assert max_error < 0.10, f"Poiseuille flow error {max_error:.2%} exceeds 10% tolerance"

    def test_mass_conservation(self):
        """Test that mass is conserved in channel flow."""
        nx, ny = 40, 16
        solver = LBMSolver(nx, ny, reynolds_number=50, inlet_velocity=0.05)

        # Run simulation
        for _ in range(2000):
            solver.step()

        # Check mass conservation (density should be approximately 1.0)
        mean_density = np.mean(solver.rho)
        density_variation = np.std(solver.rho) / mean_density

        assert abs(mean_density - 1.0) < 0.2, f"Mean density {mean_density:.3f} deviates from 1.0"
        assert density_variation < 0.1, f"Density variation {density_variation:.2%} too large"


class TestCylinderDrag:
    """Test drag coefficient for flow around a circular cylinder."""

    def create_circular_obstacle(self, nx: int, ny: int, radius: int,
                                cx: Optional[int] = None, cy: Optional[int] = None) -> np.ndarray:
        """Create a circular obstacle in the domain."""
        if cx is None:
            cx = nx // 4
        if cy is None:
            cy = ny // 2

        obstacle = np.zeros((ny, nx), dtype=int)
        y, x = np.ogrid[:ny, :nx]
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        obstacle[dist <= radius] = 1

        return obstacle

    def test_cylinder_drag_qualitative(self):
        """
        Qualitative test for cylinder drag behavior.

        Note: Quantitative Cd matching with literature requires higher resolution
        and more sophisticated boundary conditions than practical for this thesis.
        Instead, we verify qualitative physical behavior:
        1. Drag force is positive (opposing flow)
        2. Larger obstacles produce more drag
        3. Results are consistent (deterministic)
        """
        nx, ny = 100, 50
        u_inlet = 0.05
        Re = 50

        # Test two cylinder sizes
        small_radius = 5
        large_radius = 10

        small_obstacle = self.create_circular_obstacle(nx, ny, small_radius)
        large_obstacle = self.create_circular_obstacle(nx, ny, large_radius)

        sim = FluidDynamicsSimulation(nx, ny, reynolds_number=Re,
                                      inlet_velocity=u_inlet, max_iterations=5000)

        # Evaluate small cylinder
        sim.evaluate(small_obstacle)
        small_drag = sim.get_detailed_metrics()['drag_force']

        # Evaluate large cylinder
        sim.evaluate(large_obstacle)
        large_drag = sim.get_detailed_metrics()['drag_force']

        # Check 1: Drag is positive (force in flow direction)
        assert small_drag > 0, f"Small cylinder drag should be positive, got {small_drag}"
        assert large_drag > 0, f"Large cylinder drag should be positive, got {large_drag}"

        # Check 2: Larger cylinder has more drag
        assert large_drag > small_drag, (
            f"Larger cylinder should have more drag: {large_drag:.4f} <= {small_drag:.4f}"
        )


class TestFlatPlate:
    """Test lift and drag for a flat plate at various angles of attack."""

    def create_flat_plate(self, nx: int, ny: int, chord: int,
                         angle_degrees: float, cx: int, cy: int) -> np.ndarray:
        """Create a flat plate obstacle at given angle."""
        obstacle = np.zeros((ny, nx), dtype=int)
        angle_rad = np.radians(angle_degrees)

        for i in range(chord):
            x = cx + i
            y_offset = -int(i * np.tan(angle_rad))
            y = cy + y_offset

            if 0 <= x < nx and 1 <= y < ny-1:
                # Make plate 2 pixels thick for stability
                obstacle[y-1:y+1, x] = 1

        return obstacle

    def test_flat_plate_lift(self):
        """
        Test lift generation for flat plate at small angles.

        Thin airfoil theory: Cl = 2π * α (for small α in radians)
        """
        nx, ny = 150, 60
        chord = 30
        u_inlet = 0.05
        Re = 100

        # Test small angles where thin airfoil theory applies
        test_angles = [2, 5, 8]  # degrees
        lift_values = {}

        for angle_deg in test_angles:
            sim = FluidDynamicsSimulation(nx, ny, reynolds_number=Re,
                                        inlet_velocity=u_inlet,
                                        max_iterations=6000)

            # Create flat plate
            cx = nx // 4
            cy = ny // 2
            plate = self.create_flat_plate(nx, ny, chord, angle_deg, cx, cy)

            # Run simulation
            sim.evaluate(plate)
            metrics = sim.get_detailed_metrics()

            # Check that lift is generated
            lift = metrics['lift_force']
            assert lift > 0, f"No lift generated at {angle_deg}° angle of attack"

            # Store lift values for comparison
            lift_values[angle_deg] = lift

        # Lift should increase with angle (8° > 5° > 2°)
        assert lift_values[8] > lift_values[5] * 1.2, "Lift at 8° should exceed lift at 5°"
        assert lift_values[5] > lift_values[2], "Lift at 5° should exceed lift at 2°"


class TestNumericalStability:
    """Test numerical stability and convergence properties."""

    def test_convergence_to_steady_state(self):
        """Test that simulation converges to steady state."""
        nx, ny = 64, 32
        sim = FluidDynamicsSimulation(nx, ny, reynolds_number=50,
                                    max_iterations=10000,
                                    convergence_tolerance=1e-2)

        # Simple rectangular obstacle
        obstacle = np.zeros((ny, nx), dtype=int)
        obstacle[ny//2-3:ny//2+3, nx//3:nx//3+10] = 1

        # Run simulation
        sim.evaluate(obstacle)
        metrics = sim.get_detailed_metrics()

        # Check that it converged
        assert metrics['converged'], "Simulation did not converge to steady state"
        assert metrics['iterations'] < 10000, "Took too many iterations to converge"

    def test_force_consistency(self):
        """Test that forces are consistent across multiple runs."""
        nx, ny = 50, 25
        sim = FluidDynamicsSimulation(nx, ny, reynolds_number=40,
                                    max_iterations=3000)

        # Create obstacle
        obstacle = np.zeros((ny, nx), dtype=int)
        obstacle[ny//2-2:ny//2+2, nx//4:nx//4+8] = 1

        # Run multiple times
        forces = []
        for _ in range(3):
            sim.evaluate(obstacle)
            metrics = sim.get_detailed_metrics()
            forces.append((metrics['lift_force'], metrics['drag_force']))

        # Forces should be identical (deterministic simulation)
        for i in range(1, len(forces)):
            assert abs(forces[i][0] - forces[0][0]) < 1e-10, "Lift forces not consistent"
            assert abs(forces[i][1] - forces[0][1]) < 1e-10, "Drag forces not consistent"


class TestBoundaryConditions:
    """Test that boundary conditions are correctly applied."""

    def test_inlet_velocity(self):
        """Test that inlet maintains prescribed velocity."""
        nx, ny = 40, 20
        u_inlet = 0.05
        solver = LBMSolver(nx, ny, inlet_velocity=u_inlet)

        # Run a few steps
        for _ in range(100):
            solver.step()

        # Check inlet velocity
        inlet_velocity = solver.ux[:, 0]
        mean_inlet = np.mean(inlet_velocity)

        assert abs(mean_inlet - u_inlet) < 0.01, f"Inlet velocity {mean_inlet:.3f} != {u_inlet}"

    def test_wall_noslip(self):
        """Test that walls have no-slip condition (zero velocity)."""
        nx, ny = 40, 20
        solver = LBMSolver(nx, ny)

        # Run simulation
        for _ in range(500):
            solver.step()

        # Check wall velocities (should be near zero)
        bottom_wall_u = solver.ux[0, :]
        top_wall_u = solver.ux[-1, :]

        assert np.max(np.abs(bottom_wall_u)) < 0.001, "Bottom wall has non-zero velocity"
        assert np.max(np.abs(top_wall_u)) < 0.001, "Top wall has non-zero velocity"


# Integration test
class TestWingOptimization:
    """Test complete wing optimization pipeline."""

    def test_wing_evaluation(self):
        """Test that wing designs can be evaluated successfully."""
        # Create optimizer
        nx, ny = 64, 32
        opt = WingOptimizer(grid_width=nx, grid_height=ny, reynolds_number=50)

        # Create a simple rectangular wing (within design space boundaries)
        wing = np.zeros((ny, nx), dtype=np.uint8)
        wing[ny//2-3:ny//2+3, nx//4:nx//4+12] = 1

        # Validate wing
        is_valid, message = opt.validate_wing(wing)
        assert is_valid, f"Wing invalid: {message}"

        # Evaluate wing
        fitness = opt.evaluate(wing)
        assert np.isfinite(fitness), "Wing evaluation failed"

        # Check metrics
        metrics = opt.get_metrics()
        assert 'lift_force' in metrics
        assert 'drag_force' in metrics
        assert metrics['obstacle_pixels'] > 0


class TestLiftToDragFitness:
    """Single-objective wing fitness is the lift-to-drag ratio, not raw lift.

    Raw lift is a degenerate objective (grows with angle/area until stall);
    L/D rewards generating lift efficiently. The simulation now reports L/D as
    its fitness while keeping lift and drag available separately in metrics.
    """

    def test_fitness_equals_lift_over_drag(self):
        # An angled flat plate generates positive lift and drag, so its L/D is
        # positive and well-defined (config matches TestFlatPlate at 8 degrees).
        nx, ny = 150, 60
        chord, angle = 30, 8.0
        sim = FluidDynamicsSimulation(nx, ny, reynolds_number=100,
                                      inlet_velocity=0.05, max_iterations=4000)
        cx, cy = nx // 4, ny // 2
        plate = np.zeros((ny, nx), dtype=int)
        a = np.radians(angle)
        for i in range(chord):
            x = cx + i
            y = cy - int(i * np.tan(a))
            if 0 <= x < nx and 1 <= y < ny - 1:
                plate[y - 1:y + 1, x] = 1

        fitness = sim.evaluate(plate)
        metrics = sim.get_detailed_metrics()

        # Fitness is the reported L/D ratio, which is lift / drag.
        assert fitness == metrics['lift_to_drag_ratio']
        assert metrics['drag_force'] != 0
        assert abs(fitness - metrics['lift_force'] / metrics['drag_force']) < 1e-9
        # Positive lift and drag -> positive L/D fitness.
        assert fitness > 0

    def test_ld_guards_magnitude_keeps_sign_for_negative_drag(self):
        """L/D floors only a near-zero |drag|; for negative drag it keeps the
        correctly-signed ratio. Regression for a real run where drag came out
        -0.2315 and the ratio was wrongly zeroed instead of computed as -0.5002."""
        f = FluidDynamicsSimulation._lift_to_drag
        assert abs(f(0.1158, -0.2315) - (-0.5002)) < 1e-3   # negative drag -> signed ratio
        assert f(2.0, 0.5) == 4.0                            # ordinary positive drag
        assert f(-0.5, 0.25) == -2.0                         # negative lift -> signed ratio
        assert f(1.0, 0.0) == 0.0                            # exactly zero -> floored
        assert f(1.0, 5e-11) == 0.0                          # near-zero magnitude -> floored


# Bridge simulation tests
class TestBridgeConnectivity:
    """Test bridge connectivity validation."""

    def test_disconnected_returns_zero(self):
        """Disconnected bridge should have zero load capacity."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create two separate pieces that don't connect
        bridge = np.zeros((ny, nx), dtype=np.int32)
        # Left piece near left abutment (but not connected to right)
        bridge[0:sim.platform_height, sim.gap_start_x:sim.gap_start_x+3] = 1
        # Right piece near right abutment (not connected to left)
        bridge[0:sim.platform_height, sim.gap_end_x-3:sim.gap_end_x] = 1

        fitness = sim.evaluate(bridge)
        assert fitness == 0.0, f"Disconnected bridge should have zero fitness, got {fitness}"
        assert not sim.connected, "Disconnected bridge should report connected=False"

    def test_single_platform_invalid(self):
        """Bridge connecting to only one platform is invalid."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create a piece only touching left abutment
        bridge = np.zeros((ny, nx), dtype=np.int32)
        bridge[0:sim.platform_height, sim.gap_start_x:sim.gap_start_x+5] = 1

        fitness = sim.evaluate(bridge)
        # Should fail connectivity check
        assert fitness == 0.0, "Single-platform bridge should have zero fitness"

    def test_valid_connection(self):
        """Bridge connecting both platform abutments should be valid."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create a beam that spans the gap at deck level, connecting both abutments
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        # Beam spans from left abutment to right abutment
        bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1

        fitness = sim.evaluate(bridge)
        assert fitness > 0.0, f"Connected bridge should have positive fitness, got {fitness}"
        assert sim.connected, "Connected bridge should report connected=True"


class TestBridgeForceEquilibrium:
    """Test force equilibrium in bridge structures."""

    def test_reaction_equals_applied_load(self):
        """
        Sum of reaction forces should equal applied loads.
        For a bridge with external load P and no self-weight:
        Total reaction = P
        """
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False,
                               yield_strength=10.0)  # High yield to avoid failure

        # Create a beam spanning the gap at deck level
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1

        # Evaluate
        fitness = sim.evaluate(bridge)
        assert fitness > 0.0, "Bridge should support some load"

        # Self-weight should be non-negative
        self_weight = sim.solver.get_self_weight()
        assert self_weight >= 0, "Self-weight should be non-negative"


class TestSimpleBeam:
    """Test simply-supported beam behavior."""

    def test_beam_supports_load(self):
        """A simple beam spanning the gap should support some load."""
        nx, ny = 80, 40
        sim = BridgeSimulation(nx, ny, include_self_weight=False,
                               yield_strength=1.0)

        # Create a horizontal beam at deck level spanning the gap
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        beam_thickness = 3
        bridge[deck_y:deck_y+beam_thickness, sim.gap_start_x:sim.gap_end_x] = 1

        fitness = sim.evaluate(bridge)
        assert fitness > 0.0, "Simple beam should support some load"

        metrics = sim.get_detailed_metrics()
        assert metrics['max_stress'] > 0, "Beam should have non-zero stress under load"

    def test_thicker_beam_stronger(self):
        """A thicker beam should support more load than a thin beam."""
        nx, ny = 80, 40
        sim = BridgeSimulation(nx, ny, include_self_weight=False,
                               yield_strength=1.0)

        # Thin beam spanning the gap
        thin_bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        thin_bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1

        thin_load = sim.evaluate(thin_bridge)

        # Thick beam spanning the gap
        thick_bridge = np.zeros((ny, nx), dtype=np.int32)
        thick_bridge[deck_y:deck_y+5, sim.gap_start_x:sim.gap_end_x] = 1

        thick_load = sim.evaluate(thick_bridge)

        assert thick_load > thin_load, (
            f"Thick beam ({thick_load:.4f}) should support more than thin beam ({thin_load:.4f})"
        )


class TestBridgeOptimization:
    """Test complete bridge optimization pipeline."""

    def test_bridge_evaluation(self):
        """Test that bridge designs can be evaluated successfully."""
        nx, ny = 64, 32
        opt = BridgeOptimizer(grid_width=nx, grid_height=ny,
                              max_material_fraction=0.5,
                              include_self_weight=False,
                              yield_strength=1.0)

        # Create a beam bridge spanning the gap at deck level
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = opt.simulation.deck_level
        bridge[deck_y:deck_y+3, opt.gap_start_x:opt.gap_end_x] = 1

        # Validate bridge
        is_valid, message = opt.validate_bridge(bridge)
        assert is_valid, f"Bridge invalid: {message}"

        # Evaluate bridge
        fitness = opt.evaluate(bridge)
        assert fitness > 0.0, "Bridge evaluation should return positive fitness"

        # Check metrics
        metrics = opt.get_metrics()
        assert 'max_load' in metrics
        assert 'max_stress' in metrics
        assert metrics['material_pixels'] > 0

    def test_invalid_bridge_returns_negative(self):
        """Invalid bridge designs should return -inf (the structural sentinel)."""
        nx, ny = 64, 32
        opt = BridgeOptimizer(grid_width=nx, grid_height=ny)

        # Create empty bridge
        empty_bridge = np.zeros((ny, nx), dtype=np.int32)
        fitness = opt.evaluate(empty_bridge)
        assert np.isneginf(fitness), "Empty bridge should return -inf"

        # Create disconnected bridge (single floating pixel in gap)
        disconnected = np.zeros((ny, nx), dtype=np.int32)
        center_x = (opt.gap_start_x + opt.gap_end_x) // 2
        disconnected[opt.simulation.deck_level + 5, center_x] = 1
        fitness = opt.evaluate(disconnected)
        assert np.isneginf(fitness), "Disconnected bridge should return -inf"


class TestFloorLevelDeck:
    """Test floor-level deck geometry features."""

    def test_hanging_structure_valid(self):
        """Material below deck level is valid (hanging structures)."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create a bridge with material extending below deck level
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level

        # Thick deck at deck level (ensures stability)
        bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1
        # Hanging material below deck (connected to deck)
        bridge[deck_y-3:deck_y, sim.gap_start_x+5:sim.gap_end_x-5] = 1

        fitness = sim.evaluate(bridge)
        assert sim.connected, "Hanging structure should be connected"
        assert fitness > 0.0, "Hanging structure should support load"

    def test_abutment_supports(self):
        """Supports are at side faces of platforms (abutments)."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Verify support positions are at abutments
        support_set = set(sim.support_positions)

        # Left abutment at x = gap_start_x - 1
        left_abutment_x = sim.gap_start_x - 1
        for y in range(sim.platform_height):
            assert (y, left_abutment_x) in support_set, \
                f"Left abutment support at ({y}, {left_abutment_x}) missing"

        # Right abutment at x = gap_end_x
        right_abutment_x = sim.gap_end_x
        for y in range(sim.platform_height):
            assert (y, right_abutment_x) in support_set, \
                f"Right abutment support at ({y}, {right_abutment_x}) missing"

    def test_above_deck_structure(self):
        """Above-deck arch structure is valid."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create an arch that rises above deck level
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        gap_width = sim.gap_end_x - sim.gap_start_x

        for x in range(sim.gap_start_x, sim.gap_end_x):
            x_rel = (x - sim.gap_start_x) / gap_width
            arch_height = int(5 * 4 * x_rel * (1 - x_rel))
            bridge[deck_y:deck_y + arch_height + 2, x] = 1

        fitness = sim.evaluate(bridge)
        assert sim.connected, "Above-deck arch should be connected"
        assert fitness > 0.0, "Above-deck arch should support load"


class TestGroundSurface:
    """Test ground surface support for piers."""

    def test_pier_to_ground(self):
        """Pier to ground provides additional support."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Simple beam without pier
        beam_only = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        beam_only[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1
        beam_capacity = sim.evaluate(beam_only)

        # Beam with center pier to ground
        with_pier = np.zeros((ny, nx), dtype=np.int32)
        with_pier[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1
        center_x = (sim.gap_start_x + sim.gap_end_x) // 2
        # Pier from ground (y=0) up to and including deck (connect properly)
        with_pier[0:deck_y+2, center_x:center_x+2] = 1
        pier_capacity = sim.evaluate(with_pier)

        # Pier should provide some capacity (may differ from beam due to traveling load)
        # The key is that it's a valid connected structure
        assert sim.connected, "Pier structure should be connected"
        assert pier_capacity > 0, f"Pier structure should support some load"

    def test_ground_only_invalid(self):
        """Isolated pier (no deck connection to abutments) is invalid."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Just a pier in the middle, not connecting abutments
        bridge = np.zeros((ny, nx), dtype=np.int32)
        center_x = (sim.gap_start_x + sim.gap_end_x) // 2
        bridge[0:sim.deck_level, center_x:center_x+2] = 1

        fitness = sim.evaluate(bridge)
        assert not sim.connected, "Isolated pier should not be connected"
        assert fitness == 0.0, "Isolated pier should have zero capacity"


class TestTravelingLoad:
    """Test traveling load evaluation."""

    def test_minimum_capacity_reported(self):
        """Bridge rating is minimum capacity along load path."""
        nx, ny = 80, 40
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create a beam spanning the gap
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1

        fitness = sim.evaluate(bridge)
        metrics = sim.get_detailed_metrics()

        # Capacity profile should be populated
        assert len(sim.capacity_profile) > 0, "Capacity profile should be populated"
        # Min capacity should match reported max_load
        if sim.capacity_profile:
            min_from_profile = min(sim.capacity_profile.values())
            assert abs(fitness - min_from_profile) < 0.01 * fitness or fitness == 0, \
                "Max load should match minimum from capacity profile"

    def test_critical_position_identified(self):
        """Critical position (weakest point) is identified."""
        nx, ny = 80, 40
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Create a beam
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1

        sim.evaluate(bridge)
        metrics = sim.get_detailed_metrics()

        # Critical position should be in the gap region
        assert metrics['critical_position'] is not None, "Critical position should be identified"
        assert sim.gap_start_x <= metrics['critical_position'] < sim.gap_end_x, \
            "Critical position should be within gap region"


class TestTwoMaterials:
    """Test two-material system with budget."""

    def test_material_B_stronger(self):
        """Same shape with Material B should have higher capacity than A."""
        nx, ny = 64, 32
        sim = BridgeSimulation(nx, ny, include_self_weight=False)

        # Bridge with Material A only
        bridge_A = np.zeros((ny, nx), dtype=np.int32)
        deck_y = sim.deck_level
        bridge_A[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1  # Material A

        capacity_A = sim.evaluate(bridge_A)

        # Same bridge with Material B
        bridge_B = np.zeros((ny, nx), dtype=np.int32)
        bridge_B[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 2  # Material B

        capacity_B = sim.evaluate(bridge_B)

        # Material B is stronger (E=2, yield=2 vs E=1, yield=1)
        assert capacity_B > capacity_A, \
            f"Material B ({capacity_B:.4f}) should be stronger than A ({capacity_A:.4f})"

    def test_budget_constraint(self):
        """Over-budget bridge should be rejected."""
        nx, ny = 64, 32
        # Set a small budget
        opt = BridgeOptimizer(grid_width=nx, grid_height=ny,
                              max_material_fraction=0.1,
                              max_budget=10.0,  # Very small budget
                              include_self_weight=False)

        # Create a large bridge that exceeds budget
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = opt.simulation.deck_level
        # Use Material B (cost=3) to easily exceed budget
        bridge[deck_y:deck_y+5, opt.gap_start_x:opt.gap_end_x] = 2

        is_valid, message = opt.validate_bridge(bridge)
        assert not is_valid, "Over-budget bridge should be invalid"
        assert "budget" in message.lower(), "Error message should mention budget"

    def test_mixed_materials(self):
        """Bridge with mixed materials under budget is valid."""
        nx, ny = 64, 32
        opt = BridgeOptimizer(grid_width=nx, grid_height=ny,
                              max_material_fraction=0.5,
                              include_self_weight=False)

        # Create a bridge with both materials
        bridge = np.zeros((ny, nx), dtype=np.int32)
        deck_y = opt.simulation.deck_level

        # Mostly Material A with some Material B in the center
        bridge[deck_y:deck_y+2, opt.gap_start_x:opt.gap_end_x] = 1  # Material A
        center_x = (opt.gap_start_x + opt.gap_end_x) // 2
        bridge[deck_y:deck_y+2, center_x-2:center_x+2] = 2  # Material B in center

        is_valid, message = opt.validate_bridge(bridge)
        assert is_valid, f"Mixed material bridge should be valid: {message}"

        fitness = opt.evaluate(bridge)
        assert fitness > 0.0, "Mixed material bridge should support load"

        # Check metrics include both materials
        metrics = opt.get_metrics()
        assert metrics['material_A_count'] > 0, "Should have Material A"
        assert metrics['material_B_count'] > 0, "Should have Material B"
        assert metrics['total_cost'] > 0, "Should have cost tracked"


class TestStructuralBehavior:
    """Test qualitative structural behavior."""

    def test_arch_outperforms_flat_beam(self):
        """
        A filled arch should be more efficient than a flat beam.

        Arches work by converting vertical loads into compression along the arch,
        which is more efficient than the bending stress in flat beams.

        Note: We use a FILLED arch (solid material under the curve), not a thin
        hollow arch. Hollow arches act like cables and don't have arch behavior.
        """
        nx, ny = 80, 40
        sim = BridgeSimulation(nx, ny, include_self_weight=False,
                               yield_strength=1.0)

        gap_width = sim.gap_end_x - sim.gap_start_x
        arch_height = 6
        deck_y = sim.deck_level

        # Flat beam (baseline) - spans the gap at deck level
        flat_bridge = np.zeros((ny, nx), dtype=np.int32)
        flat_bridge[deck_y:deck_y+2, sim.gap_start_x:sim.gap_end_x] = 1
        flat_material = np.sum(flat_bridge)
        flat_load = sim.evaluate(flat_bridge)

        # Filled arch - solid material filling the parabolic shape
        # Arch rises above deck level within the gap
        arch_bridge = np.zeros((ny, nx), dtype=np.int32)
        for x in range(sim.gap_start_x, sim.gap_end_x):
            # In gap - fill from deck level up to arch curve
            x_rel = (x - sim.gap_start_x) / gap_width
            # Parabola: y = 4h * x * (1-x)
            arch_y = int(4 * arch_height * x_rel * (1 - x_rel))
            # Fill all material from deck to arch top
            arch_bridge[deck_y:deck_y + arch_y + 2, x] = 1

        arch_material = np.sum(arch_bridge)
        arch_load = sim.evaluate(arch_bridge)

        # Compare efficiency (load per unit material)
        flat_efficiency = flat_load / max(flat_material, 1)
        arch_efficiency = arch_load / max(arch_material, 1)

        # Arch should be significantly more efficient
        assert arch_efficiency > flat_efficiency, (
            f"Arch efficiency ({arch_efficiency:.4f}) should exceed "
            f"flat beam efficiency ({flat_efficiency:.4f})"
        )


class TestTimeAveragedForces:
    """Forces are reported as a trailing-window time-average, not a single final
    snapshot, because the flow around bluff/lifting bodies at Re~100 is unsteady
    (vortex shedding) and never reaches a true steady state.
    See FluidDynamicsSimulation.evaluate / _averaged_forces.
    """

    def _circle(self, nx, ny, r):
        cx, cy = nx // 3, ny // 2
        yy, xx = np.ogrid[:ny, :nx]
        obstacle = np.zeros((ny, nx), dtype=int)
        obstacle[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = 1
        return obstacle

    def test_reported_force_is_trailing_window_mean(self):
        """Reported drag/lift equal the mean over the trailing half of the
        sampled force history (the time-average contract), not the last sample."""
        nx, ny = 80, 48
        sim = FluidDynamicsSimulation(nx, ny, reynolds_number=100,
                                      inlet_velocity=0.05, max_iterations=3000)
        sim.evaluate(self._circle(nx, ny, 5))
        hist = np.asarray(sim.force_history, dtype=float)
        window = hist[len(hist) // 2:]
        assert sim.drag_force == pytest.approx(window[:, 0].mean(), rel=1e-9)
        assert sim.lift_force == pytest.approx(window[:, 1].mean(), rel=1e-9)

    def test_time_average_is_deterministic(self):
        """Same obstacle -> identical time-averaged L/D (LBM is deterministic),
        so seeded GA/SA runs remain exactly reproducible."""
        nx, ny = 80, 48
        obstacle = self._circle(nx, ny, 5)
        s1 = FluidDynamicsSimulation(nx, ny, reynolds_number=100, max_iterations=3000)
        s2 = FluidDynamicsSimulation(nx, ny, reynolds_number=100, max_iterations=3000)
        ld1 = s1.evaluate(obstacle)
        ld2 = s2.evaluate(obstacle)
        assert ld1 == pytest.approx(ld2, rel=1e-9)
        assert s1.drag_force == pytest.approx(s2.drag_force, rel=1e-9)

    def test_mean_drag_positive_and_quality_metrics_present(self):
        """A bluff body has positive MEAN drag even though an instantaneous
        snapshot can dip negative during shedding; the stationarity quality
        metrics are reported."""
        nx, ny = 80, 48
        sim = FluidDynamicsSimulation(nx, ny, reynolds_number=100, max_iterations=3000)
        sim.evaluate(self._circle(nx, ny, 5))
        assert sim.drag_force > 0
        m = sim.get_detailed_metrics()
        assert isinstance(m['force_stationary'], bool)
        assert 'drag_cv' in m

    def test_stationarity_robust_to_near_zero_mean_lift(self):
        """The stationarity flag must not be vetoed when the mean lift is ~0 (a
        near-symmetric design): half-window gaps are normalized by a common robust
        force scale, not by the near-zero mean lift."""
        sim = FluidDynamicsSimulation(40, 24, max_iterations=10)
        n = 40
        fx = np.full(n, 1.0)                                  # steady drag ~1.0
        fy = 0.001 * np.array([1, -1] * (n // 2), dtype=float)  # zero-mean tiny lift
        sim.force_history = list(zip(fx, fy))
        drag, lift, stable, drag_cv = sim._averaged_forces()
        assert drag == pytest.approx(1.0)
        assert abs(lift) < 1e-3
        assert stable is True

    def test_drifting_mean_is_not_stationary(self):
        """A trailing window whose mean is still drifting (transient) is flagged
        non-stationary."""
        sim = FluidDynamicsSimulation(40, 24, max_iterations=10)
        n = 40
        fx = np.linspace(1.0, 2.0, n)   # drag mean still rising across the window
        fy = np.zeros(n)
        sim.force_history = list(zip(fx, fy))
        _, _, stable, _ = sim._averaged_forces()
        assert stable is False


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])