"""
Wing-specific optimization interface.
Handles wing design constraints and connectivity validation.
"""

import numpy as np
from scipy import ndimage
from typing import Optional, Tuple, Any
from .fluid_dynamics import FluidDynamicsSimulation


class WingOptimizer:
    """
    Interface between optimizers and fluid simulation for wing design.

    Handles:
    - Wing connectivity validation
    - Material budget constraints
    - Design space restrictions
    """

    def __init__(self, grid_width: int, grid_height: int,
                 max_material_fraction: float = 0.3,
                 reynolds_number: float = 100.0,
                 inlet_velocity: float = 0.05,
                 max_iterations: int = 10000):
        """
        Initialize wing optimizer.

        Args:
            grid_width: Grid width in cells
            grid_height: Grid height in cells
            max_material_fraction: Maximum fraction of grid that can be material
            reynolds_number: Target Reynolds number for flow
            inlet_velocity: Inlet velocity in lattice units
            max_iterations: Maximum LBM iterations per evaluation
        """
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.max_material_pixels = int(max_material_fraction * grid_width * grid_height)

        # Create fluid simulation
        self.simulation = FluidDynamicsSimulation(
            grid_width, grid_height,
            reynolds_number=reynolds_number,
            inlet_velocity=inlet_velocity,
            max_iterations=max_iterations
        )

        # Design space mask (where wing can exist)
        self.design_mask = self._create_design_mask()

        # Track last evaluation validity so get_metrics() never returns stale data
        self._last_valid = False
        self._last_invalid_reason = "No evaluation performed"

    def _create_design_mask(self) -> np.ndarray:
        """
        Create mask defining where wing material can be placed.

        Returns:
            Boolean mask (True where material is allowed)
        """
        mask = np.ones((self.grid_height, self.grid_width), dtype=bool)

        # Don't allow material too close to boundaries
        boundary_buffer = 2
        mask[:boundary_buffer, :] = False  # Bottom
        mask[-boundary_buffer:, :] = False  # Top
        mask[:, :boundary_buffer] = False  # Left (inlet)
        mask[:, -boundary_buffer:] = False  # Right (outlet)

        return mask

    def validate_wing(self, pixel_array: np.ndarray) -> Tuple[bool, str]:
        """
        Validate that wing design meets all constraints.

        Args:
            pixel_array: Proposed wing design (1=material, 0=air)

        Returns:
            is_valid: True if design is valid
            message: Explanation of validation result
        """
        # Check material budget
        material_count = np.sum(pixel_array)
        if material_count > self.max_material_pixels:
            return False, f"Too much material: {material_count} > {self.max_material_pixels}"

        if material_count == 0:
            return False, "No material present"

        # Check if wing is within design space
        if np.any(pixel_array & ~self.design_mask):
            return False, "Material outside design space"

        # Check connectivity
        if not self.is_connected(pixel_array):
            return False, "Wing is not fully connected"

        return True, "Valid wing design"

    def is_connected(self, pixel_array: np.ndarray) -> bool:
        """
        Check if all wing pixels form a single connected component.

        Args:
            pixel_array: Wing design

        Returns:
            True if wing is fully connected
        """
        # Label connected components
        labeled_array, num_features = ndimage.label(pixel_array)

        # Should have exactly one component
        return num_features == 1

    def evaluate(self, pixel_array: np.ndarray) -> float:
        """
        Evaluate wing design with constraint checking.

        Args:
            pixel_array: Wing design

        Returns:
            Fitness value (-inf if structurally invalid). A finite return is a
            real score even when negative: the L/D ratio is unbounded below, so
            a valid downforce wing can score below zero. Invalidity is signalled
            by the non-finite sentinel, never by the sign/magnitude of a score.
        """
        # Validate design
        is_valid, message = self.validate_wing(pixel_array)

        if not is_valid:
            self._last_valid = False
            self._last_invalid_reason = message
            return -np.inf

        # Run fluid simulation
        self._last_valid = True
        return self.simulation.evaluate(pixel_array)

    def get_metrics(self) -> dict:
        """Get detailed metrics from last evaluation."""
        if not self._last_valid:
            return {'valid': False, 'reason': self._last_invalid_reason}
        return self.simulation.get_detailed_metrics()

    def visualize(self, show: bool = True) -> Optional[Any]:
        """Visualize current wing and flow field."""
        return self.simulation.visualize(show=show)
