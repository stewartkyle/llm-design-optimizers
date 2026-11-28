"""
Bridge-specific optimization interface.
Handles bridge design constraints and connectivity validation.
"""

import numpy as np
from scipy import ndimage
from typing import Optional, Tuple, Any
from .rigid_body import BridgeSimulation


class BridgeOptimizer:
    """
    Interface between optimizers and bridge simulation.

    Handles:
    - Bridge connectivity validation (must connect both platforms)
    - Material budget constraints (both pixel count and cost-based)
    - Design space restrictions (cannot place material in platform regions)

    Supports two materials:
    - Material A (pixel value 1): Cost = 1.0
    - Material B (pixel value 2): Cost = 3.0
    """

    def __init__(self, grid_width: int, grid_height: int,
                 max_material_fraction: float = 0.3,
                 max_budget: float = None,
                 gap_start_x: int = None,
                 gap_end_x: int = None,
                 platform_height: int = None,
                 **simulation_kwargs):
        """
        Initialize bridge optimizer.

        Args:
            grid_width: Grid width in cells
            grid_height: Grid height in cells
            max_material_fraction: Maximum fraction of design space that can be material
            max_budget: Maximum total cost (if None, calculated from max_material_fraction)
            gap_start_x: Left edge of gap (default: 30% of width)
            gap_end_x: Right edge of gap (default: 70% of width)
            platform_height: Height of platforms (default: 20% of height)
            **simulation_kwargs: Additional arguments passed to BridgeSimulation
        """
        self.grid_width = grid_width
        self.grid_height = grid_height

        # Create bridge simulation
        self.simulation = BridgeSimulation(
            grid_width, grid_height,
            gap_start_x=gap_start_x,
            gap_end_x=gap_end_x,
            platform_height=platform_height,
            **simulation_kwargs
        )

        # Get geometry from simulation
        self.gap_start_x = self.simulation.gap_start_x
        self.gap_end_x = self.simulation.gap_end_x
        self.platform_height = self.simulation.platform_height

        # Design space mask (where bridge material can be placed)
        self.design_mask = self.simulation.get_design_space_mask()

        # Calculate material budget based on design space (not full grid)
        design_space_size = np.sum(self.design_mask)
        self.max_material_pixels = int(max_material_fraction * design_space_size)

        # Calculate cost budget
        # Default: enough budget for max_material_fraction using cheapest material (A)
        if max_budget is None:
            self.max_budget = self.max_material_pixels * BridgeSimulation.MATERIAL_A['cost']
        else:
            self.max_budget = max_budget

        # Track last evaluation validity so get_metrics() never returns stale data
        self._last_valid = False
        self._last_invalid_reason = "No evaluation performed"

    def validate_bridge(self, pixel_array: np.ndarray) -> Tuple[bool, str]:
        """
        Validate that bridge design meets all constraints.

        Args:
            pixel_array: Proposed bridge design (0=empty, 1=material A, 2=material B)

        Returns:
            is_valid: True if design is valid
            message: Explanation of validation result
        """
        # Check for any material present
        material_count = np.sum(pixel_array > 0)
        if material_count == 0:
            return False, "No material present"

        # Check material pixel budget
        if material_count > self.max_material_pixels:
            return False, f"Too much material: {material_count} > {self.max_material_pixels}"

        # Check cost budget
        count_A = np.sum(pixel_array == 1)
        count_B = np.sum(pixel_array == 2)
        total_cost = (count_A * BridgeSimulation.MATERIAL_A['cost'] +
                      count_B * BridgeSimulation.MATERIAL_B['cost'])
        if total_cost > self.max_budget:
            return False, f"Over budget: {total_cost:.1f} > {self.max_budget:.1f}"

        # Check if material is within design space (not in platform regions)
        material_mask = pixel_array > 0
        if np.any(material_mask & ~self.design_mask):
            return False, "Material placed in platform region"

        # Check connectivity (must connect both platforms)
        if not self.is_connected_to_platforms(pixel_array):
            return False, "Bridge does not connect both platforms"

        return True, "Valid bridge design"

    def is_connected_to_platforms(self, pixel_array: np.ndarray) -> bool:
        """
        Check if bridge connects both platform abutments.

        Args:
            pixel_array: Bridge design (0=empty, 1=material A, 2=material B)

        Returns:
            True if a single component touches both abutment zones
        """
        # Convert to binary mask (any material)
        material_mask = pixel_array > 0

        if not np.any(material_mask):
            return False

        # Label connected components (8-connectivity)
        structure = np.ones((3, 3))
        labeled, num_features = ndimage.label(material_mask, structure=structure)

        if num_features == 0:
            return False

        ny = pixel_array.shape[0]
        nx = pixel_array.shape[1]

        # Define abutment zones (1-pixel buffer adjacent to platforms)
        # Left abutment: columns gap_start_x-1 and gap_start_x
        left_start = max(0, self.gap_start_x - 1)
        left_end = min(nx, self.gap_start_x + 1)
        left_abutment_zone = labeled[:self.platform_height, left_start:left_end]

        # Right abutment: columns gap_end_x-1 and gap_end_x
        right_start = max(0, self.gap_end_x - 1)
        right_end = min(nx, self.gap_end_x + 1)
        right_abutment_zone = labeled[:self.platform_height, right_start:right_end]

        left_labels = set(np.unique(left_abutment_zone)) - {0}
        right_labels = set(np.unique(right_abutment_zone)) - {0}

        # A component must touch both abutment zones
        connected_labels = left_labels & right_labels
        return len(connected_labels) > 0

    def evaluate(self, pixel_array: np.ndarray) -> float:
        """
        Evaluate bridge design with constraint checking.

        Args:
            pixel_array: Bridge design

        Returns:
            Maximum load capacity (-inf if invalid). Valid bridges always score
            a non-negative load; invalidity is signalled by the non-finite
            sentinel so optimizers test feasibility via np.isfinite rather than
            a magnitude threshold (shared convention with WingOptimizer).
        """
        # Validate design
        is_valid, message = self.validate_bridge(pixel_array)

        if not is_valid:
            self._last_valid = False
            self._last_invalid_reason = message
            return -np.inf

        # Run bridge simulation
        self._last_valid = True
        return self.simulation.evaluate(pixel_array)

    def get_metrics(self) -> dict:
        """Get detailed metrics from last evaluation."""
        if not self._last_valid:
            return {'valid': False, 'reason': self._last_invalid_reason}
        return self.simulation.get_detailed_metrics()

    def visualize(self, show: bool = True) -> Optional[Any]:
        """Visualize current bridge and stress field."""
        return self.simulation.visualize(show=show)

    def get_design_mask(self) -> np.ndarray:
        """Return mask indicating valid design space."""
        return self.design_mask.copy()
