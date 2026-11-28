"""
Abstract base class for all physics simulations.
Defines the common interface that optimizers will use.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Tuple, Optional, Any


class BaseSimulation(ABC):
    """
    Abstract base class for physics simulations.

    All simulations use a grid-based representation with:
    - Origin at bottom-left corner
    - x-axis pointing right
    - y-axis pointing up
    - Cell states: 0=empty/air, 1=solid/material, 2+=special
    """

    def __init__(self, grid_width: int, grid_height: int):
        """
        Initialize simulation with given grid dimensions.

        Args:
            grid_width: Number of cells in x-direction
            grid_height: Number of cells in y-direction
        """
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.grid_shape = (grid_height, grid_width)  # Note: numpy uses (rows, cols)

        # Current state
        self.current_solution = None
        self.current_fitness = None
        self.detailed_metrics = {}

    @abstractmethod
    def evaluate(self, pixel_array: np.ndarray) -> float:
        """
        Evaluate a solution and return scalar fitness value.

        Args:
            pixel_array: 2D array of shape (height, width) with cell states

        Returns:
            Scalar fitness value (higher is better)
        """
        pass

    @abstractmethod
    def get_detailed_metrics(self) -> Dict[str, Any]:
        """
        Return detailed metrics from the last evaluation.

        Returns:
            Dictionary containing simulation-specific metrics
        """
        pass

    @abstractmethod
    def visualize(self, show: bool = True) -> Optional[Any]:
        """
        Generate visualization of current simulation state.

        Args:
            show: If True, display the visualization immediately

        Returns:
            Figure object or None
        """
        pass

    def reset(self) -> None:
        """Reset simulation to initial state."""
        self.current_solution = None
        self.current_fitness = None
        self.detailed_metrics = {}

    def validate_pixel_array(self, pixel_array: np.ndarray) -> None:
        """
        Validate that pixel array has correct shape and values.

        Args:
            pixel_array: Array to validate

        Raises:
            ValueError: If array has wrong shape, non-integer dtype, or negative values
        """
        if pixel_array.shape != self.grid_shape:
            raise ValueError(f"Expected shape {self.grid_shape}, got {pixel_array.shape}")

        if not np.issubdtype(pixel_array.dtype, np.integer):
            raise ValueError(f"Pixel array must contain integers, got {pixel_array.dtype}")

        if np.any(pixel_array < 0):
            raise ValueError("Pixel array cannot contain negative values")

    def get_grid_coordinates(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get coordinate arrays for the grid.

        Returns:
            x_coords: 2D array of x-coordinates
            y_coords: 2D array of y-coordinates
        """
        x = np.arange(self.grid_width)
        y = np.arange(self.grid_height)
        x_coords, y_coords = np.meshgrid(x, y)
        return x_coords, y_coords

    def get_resolution_name(self) -> str:
        """Get human-readable name for current resolution."""
        size = self.grid_width * self.grid_height
        if size <= 128 * 64:
            return "small"
        elif size <= 256 * 128:
            return "medium"
        elif size <= 512 * 256:
            return "large"
        else:
            return "custom"