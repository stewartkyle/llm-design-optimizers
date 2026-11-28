"""
Rigid-body bridge simulation using static structural analysis.
Evaluates bridge designs by finding the maximum load they can support.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from typing import Dict, Optional, Any, Tuple, List
from .base_simulation import BaseSimulation
from .static_solver import StaticSolver


class BridgeSimulation(BaseSimulation):
    """
    2D bridge simulation for structural optimization.

    The bridge spans between two elevated platforms with the deck at floor level
    (level with the platform surface). A traveling load crosses the bridge;
    the minimum capacity along the path is the bridge's rating.

    Supports two materials:
    - Material A (pixel value 1): Cheaper, weaker
    - Material B (pixel value 2): More expensive, stronger

    Problem geometry:
    - Left platform:  x in [0, gap_start_x), y in [0, platform_height)
    - Right platform: x in [gap_end_x, grid_width), y in [0, platform_height)
    - Gap region: x in [gap_start_x, gap_end_x)
    - Deck level: y = platform_height - 1 (level with platform surface)
    - Ground level: y = 0 (foundation for piers within gap)
    - Supports: Abutments at side faces of platforms + ground contact points

    Bridge material can be placed:
    - In the gap region at any y level (hanging structures, arches, piers)
    - Above platform level anywhere
    """

    # Material property definitions
    MATERIAL_A = {'E': 1.0, 'yield': 1.0, 'cost': 1.0}
    MATERIAL_B = {'E': 2.0, 'yield': 2.0, 'cost': 3.0}

    def __init__(self, grid_width: int, grid_height: int,
                 gap_start_x: int = None,
                 gap_end_x: int = None,
                 platform_height: int = None,
                 youngs_modulus: float = 1.0,
                 yield_strength: float = 1.0,
                 density: float = 0.01,
                 include_self_weight: bool = True,
                 load_search_tolerance: float = 0.01,
                 max_load_estimate: float = 100.0,
                 coarse_load_interval: int = 4):
        """
        Initialize bridge simulation.

        Args:
            grid_width: Number of cells in x-direction
            grid_height: Number of cells in y-direction
            gap_start_x: Left edge of gap (default: 30% of width)
            gap_end_x: Right edge of gap (default: 70% of width)
            platform_height: Height of platforms (default: 20% of height)
            youngs_modulus: Default material stiffness (used for single-material mode)
            yield_strength: Default stress threshold for failure
            density: Material density for self-weight
            include_self_weight: Include gravitational loading
            load_search_tolerance: Binary search convergence tolerance
            max_load_estimate: Initial upper bound for load search
            coarse_load_interval: Pixel spacing for coarse pass (1 = no coarse pass)
        """
        super().__init__(grid_width, grid_height)

        # Set default geometry (gap = 40% of width in center)
        if gap_start_x is None:
            gap_start_x = int(0.3 * grid_width)
        if gap_end_x is None:
            gap_end_x = int(0.7 * grid_width)
        if platform_height is None:
            platform_height = max(int(0.2 * grid_height), 2)

        self.gap_start_x = gap_start_x
        self.gap_end_x = gap_end_x
        self.platform_height = platform_height

        # Deck level is at the top surface of platforms (floor-level deck)
        self.deck_level = platform_height - 1

        # Ground level is at y=0 (foundation for piers)
        self.ground_level = 0

        # Default material properties (for single-material mode compatibility)
        self.E = youngs_modulus
        self.sigma_yield = yield_strength
        self.rho = density
        self.include_self_weight = include_self_weight

        # Search parameters
        self.load_search_tolerance = load_search_tolerance
        self.max_load_estimate = max_load_estimate

        # Load position will be determined dynamically for traveling load
        self.load_x = (gap_start_x + gap_end_x) // 2  # Initial estimate
        self.load_y = self.deck_level

        # Compute abutment support positions (side faces of platforms)
        self.support_positions = self._compute_support_positions()

        # Initialize solver
        self.solver = StaticSolver(
            grid_width, grid_height,
            youngs_modulus=youngs_modulus,
            yield_strength=yield_strength,
            density=density,
            include_self_weight=include_self_weight
        )

        # Results
        self.max_load = 0.0
        self.max_stress = 0.0
        self.failure_location = None
        self.connected = False

        # Material count tracking
        self.material_A_count = 0
        self.material_B_count = 0
        self.total_cost = 0.0

        # Traveling load results
        self.critical_position = None  # x-coordinate of minimum capacity point
        self.capacity_profile = {}  # {x: capacity} for visualization
        self.load_sample_interval = 1  # Sample every N pixels (1 = all)
        self.coarse_load_interval = max(1, coarse_load_interval)

    def _compute_support_positions(self) -> List[Tuple[int, int]]:
        """
        Compute abutment support positions at side faces of platforms.

        Abutments are the vertical faces where the bridge connects to platforms:
        - Left abutment: x = gap_start_x - 1 (right edge of left platform)
        - Right abutment: x = gap_end_x (left edge of right platform)

        For each abutment, supports span from ground to deck level.
        """
        supports = []

        # Left abutment (right edge of left platform)
        x_left = self.gap_start_x - 1
        if x_left >= 0:
            for y in range(self.platform_height):
                supports.append((y, x_left))

        # Right abutment (left edge of right platform)
        x_right = self.gap_end_x
        if x_right < self.grid_width:
            for y in range(self.platform_height):
                supports.append((y, x_right))

        return supports

    def _get_all_supports(self, pixel_array: np.ndarray) -> List[Tuple[int, int]]:
        """
        Get all support positions including dynamic ground contact points.

        Supports include:
        1. Fixed abutment positions (side faces of platforms)
        2. Ground contact points (where material touches y=0 in gap region)

        Args:
            pixel_array: Current bridge design

        Returns:
            List of (y, x) support positions
        """
        supports = list(self.support_positions)  # Start with abutments

        # Add ground contact points within the gap region
        for x in range(self.gap_start_x, self.gap_end_x):
            if pixel_array[self.ground_level, x] > 0:
                supports.append((self.ground_level, x))

        return supports

    def _build_material_fields(self, pixel_array: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build per-pixel Young's modulus and yield strength arrays.

        Pixel values:
        - 0: Empty (no material)
        - 1: Material A (weaker, cheaper)
        - 2: Material B (stronger, more expensive)

        For backwards compatibility, a boolean array (all True/False or 0/1)
        uses the default material properties.

        Args:
            pixel_array: 2D array with pixel values 0, 1, or 2

        Returns:
            E_field: Per-pixel Young's modulus
            sigma_yield_field: Per-pixel yield strength
        """
        E_field = np.zeros_like(pixel_array, dtype=float)
        sigma_yield_field = np.zeros_like(pixel_array, dtype=float)

        # Check if this is a multi-material design (has values > 1)
        has_material_B = np.any(pixel_array == 2)

        if has_material_B:
            # Multi-material mode: use defined material properties
            mask_A = pixel_array == 1
            mask_B = pixel_array == 2

            E_field[mask_A] = self.MATERIAL_A['E']
            E_field[mask_B] = self.MATERIAL_B['E']

            sigma_yield_field[mask_A] = self.MATERIAL_A['yield']
            sigma_yield_field[mask_B] = self.MATERIAL_B['yield']

            # Track material counts
            self.material_A_count = int(np.sum(mask_A))
            self.material_B_count = int(np.sum(mask_B))
            self.total_cost = (self.material_A_count * self.MATERIAL_A['cost'] +
                               self.material_B_count * self.MATERIAL_B['cost'])
        else:
            # Single-material mode (backwards compatibility)
            # Use default E and sigma_yield from __init__
            mask = pixel_array > 0
            E_field[mask] = self.E
            sigma_yield_field[mask] = self.sigma_yield

            self.material_A_count = int(np.sum(mask))
            self.material_B_count = 0
            self.total_cost = self.material_A_count * self.MATERIAL_A['cost']

        return E_field, sigma_yield_field

    def evaluate(self, pixel_array: np.ndarray) -> float:
        """
        Evaluate bridge design by finding maximum sustainable load.

        Args:
            pixel_array: 2D array where 1 indicates bridge material, 0 is empty

        Returns:
            Maximum load before failure (fitness value)
        """
        self.validate_pixel_array(pixel_array)
        self.current_solution = pixel_array.copy()

        # Check connectivity (must connect load point to both platforms)
        self.connected = self._check_connectivity(pixel_array)
        if not self.connected:
            self.max_load = 0.0
            self.max_stress = 0.0
            self.current_fitness = 0.0
            self._update_metrics()
            return 0.0

        # Find maximum sustainable load via binary search
        self.max_load = self._find_max_load(pixel_array)
        self.current_fitness = self.max_load

        self._update_metrics()
        return self.current_fitness

    def _check_connectivity(self, pixel_array: np.ndarray) -> bool:
        """
        Check if bridge connects both platform abutments.
        Uses 8-connected labeling.

        A bridge is connected if a single component touches both abutment zones:
        - Left abutment zone: x in [gap_start_x - 1, gap_start_x + 1), y in [0, platform_height)
        - Right abutment zone: x in [gap_end_x - 1, gap_end_x + 1), y in [0, platform_height)

        This checks for material adjacent to the abutment faces.
        """
        # Convert to binary mask if multi-material
        material_mask = pixel_array > 0

        if not np.any(material_mask):
            return False

        # Label connected components (8-connectivity)
        structure = np.ones((3, 3))
        labeled, num_features = ndimage.label(material_mask, structure=structure)

        if num_features == 0:
            return False

        # Define abutment zones (1-pixel buffer adjacent to platforms)
        # Left abutment: columns gap_start_x-1 and gap_start_x (edge of platform and first gap column)
        left_start = max(0, self.gap_start_x - 1)
        left_end = min(self.grid_width, self.gap_start_x + 1)
        left_abutment_zone = labeled[:self.platform_height, left_start:left_end]

        # Right abutment: columns gap_end_x-1 and gap_end_x (last gap column and edge of platform)
        right_start = max(0, self.gap_end_x - 1)
        right_end = min(self.grid_width, self.gap_end_x + 1)
        right_abutment_zone = labeled[:self.platform_height, right_start:right_end]

        left_labels = set(np.unique(left_abutment_zone)) - {0}
        right_labels = set(np.unique(right_abutment_zone)) - {0}

        # A component must touch both abutment zones
        connected_labels = left_labels & right_labels
        return len(connected_labels) > 0

    def _find_deck_surface(self, pixel_array: np.ndarray, x: int) -> Optional[int]:
        """
        Find the y-coordinate of the deck surface at a given x position.

        The deck surface is where a traveling load would rest - the topmost
        material pixel at or below the deck level.

        Args:
            pixel_array: Bridge design
            x: X-coordinate to check

        Returns:
            Y-coordinate of deck surface, or None if no material at this x
        """
        if x < 0 or x >= self.grid_width:
            return None

        # Look for topmost material in this column at or below deck level
        # Also check above deck level for bridges that might be higher
        column = pixel_array[:, x]
        material_rows = np.where(column > 0)[0]

        if len(material_rows) == 0:
            return None

        # Return the topmost material pixel
        return int(material_rows[-1])

    def _find_load_position(self, pixel_array: np.ndarray) -> Tuple[int, int]:
        """
        Find the actual load application point on the bridge.

        The load is applied at the topmost material pixel in the center of the gap.
        This ensures the load is actually applied to the bridge structure.
        """
        center_x = (self.gap_start_x + self.gap_end_x) // 2

        # Find topmost material in the gap center column
        load_y = self._find_deck_surface(pixel_array, center_x)

        if load_y is not None:
            return load_y, center_x

        # No material at center - find nearest column with material
        for dx in range(1, self.grid_width):
            for x in [center_x - dx, center_x + dx]:
                load_y = self._find_deck_surface(pixel_array, x)
                if load_y is not None:
                    return load_y, x

        # No material found at all
        return self.deck_level, center_x

    def _find_max_load_at_position(self, load_y: int, load_x: int) -> float:
        """
        Binary search for maximum sustainable load at a specific position.

        Assumes solver structure, supports, and factorization are already set.

        Args:
            load_y: Y-coordinate of load application point
            load_x: X-coordinate of load application point

        Returns:
            Maximum load before failure at this position
        """
        # Check if structure survives with zero external load
        if not self.solver.solve_fast(load_y, load_x, 0.0):
            return 0.0

        # Find upper bound that causes failure
        load_min = 0.0
        load_max = self.max_load_estimate

        while self.solver.solve_fast(load_y, load_x, load_max):
            load_max *= 2.0
            if load_max > 1e10:
                return load_max

        # Binary search
        while (load_max - load_min) > self.load_search_tolerance * max(load_max, 1.0):
            load_mid = (load_min + load_max) / 2.0

            if self.solver.solve_fast(load_y, load_x, load_mid):
                load_min = load_mid
            else:
                load_max = load_mid

        return load_min

    def _find_max_load(self, pixel_array: np.ndarray) -> float:
        """
        Find maximum sustainable load using traveling load evaluation.

        The load travels across the bridge from gap_start_x to gap_end_x.
        The bridge's rating is the minimum capacity encountered along the path.

        Uses a two-pass strategy when coarse_load_interval > 1:
        1. Coarse pass: sample every N pixels to find weak regions
        2. Fine pass: sample every pixel within weak regions

        Returns the minimum capacity along the load path.
        """
        # Build per-pixel material property arrays
        E_field, sigma_yield_field = self._build_material_fields(pixel_array)

        # Set structure with material properties
        self.solver.set_structure(pixel_array, E_field=E_field, sigma_yield_field=sigma_yield_field)

        # Get all supports including ground contact points (piers)
        all_supports = self._get_all_supports(pixel_array)
        self.solver.set_supports(all_supports)

        # Pre-factorize stiffness matrix (K depends only on structure+supports)
        if not self.solver.factorize():
            self.max_stress = 0.0
            self.failure_location = None
            return 0.0

        gap_width = self.gap_end_x - self.gap_start_x
        use_coarse = self.coarse_load_interval > 1 and gap_width > self.coarse_load_interval * 3

        if not use_coarse:
            # Single-pass: sample every position
            min_capacity, critical_x = self._sample_load_range(
                pixel_array, self.gap_start_x, self.gap_end_x, 1)
        else:
            # Pass 1: coarse sampling
            coarse_caps = {}
            for load_x in range(self.gap_start_x, self.gap_end_x, self.coarse_load_interval):
                load_y = self._find_deck_surface(pixel_array, load_x)
                if load_y is not None:
                    coarse_caps[load_x] = self._find_max_load_at_position(load_y, load_x)

            if not coarse_caps:
                self.max_stress = 0.0
                self.failure_location = None
                self.critical_position = None
                self.capacity_profile = {}
                return 0.0

            # Find the 3 lowest-capacity coarse sample points
            sorted_xs = sorted(coarse_caps, key=lambda x: coarse_caps[x])
            n_refine = min(3, len(sorted_xs))
            refine_centers = sorted_xs[:n_refine]

            # Pass 2: fine sampling around weak regions
            self.capacity_profile = dict(coarse_caps)
            min_capacity = float('inf')
            critical_x = None
            half_window = self.coarse_load_interval

            for cx in refine_centers:
                fine_start = max(self.gap_start_x, cx - half_window)
                fine_end = min(self.gap_end_x, cx + half_window + 1)
                for load_x in range(fine_start, fine_end):
                    if load_x in self.capacity_profile:
                        cap = self.capacity_profile[load_x]
                    else:
                        load_y = self._find_deck_surface(pixel_array, load_x)
                        if load_y is None:
                            continue
                        cap = self._find_max_load_at_position(load_y, load_x)
                        self.capacity_profile[load_x] = cap
                    if cap < min_capacity:
                        min_capacity = cap
                        critical_x = load_x

            # Also check coarse samples for global min
            for x, cap in coarse_caps.items():
                if cap < min_capacity:
                    min_capacity = cap
                    critical_x = x

        # Store critical position
        self.critical_position = critical_x

        # If no valid load positions found, return 0
        if min_capacity == float('inf'):
            self.max_stress = 0.0
            self.failure_location = None
            return 0.0

        # Final evaluation at critical position for stress/failure info
        if critical_x is not None:
            load_y = self._find_deck_surface(pixel_array, critical_x)
            if load_y is not None:
                self.solver.solve_fast(load_y, critical_x, min_capacity)
                self.max_stress = self.solver.get_max_stress()
                self.failure_location = self.solver.failure_location

        return min_capacity

    def _sample_load_range(self, pixel_array: np.ndarray,
                           start_x: int, end_x: int,
                           interval: int) -> Tuple[float, Optional[int]]:
        """Sample load positions in a range and return (min_capacity, critical_x)."""
        min_capacity = float('inf')
        critical_x = None
        self.capacity_profile = {}

        for load_x in range(start_x, end_x, interval):
            load_y = self._find_deck_surface(pixel_array, load_x)
            if load_y is None:
                continue
            capacity = self._find_max_load_at_position(load_y, load_x)
            self.capacity_profile[load_x] = capacity
            if capacity < min_capacity:
                min_capacity = capacity
                critical_x = load_x

        return min_capacity, critical_x

    def _update_metrics(self) -> None:
        """Update detailed metrics dictionary."""
        material_count = np.sum(self.current_solution > 0) if self.current_solution is not None else 0

        self.detailed_metrics = {
            'max_load': self.max_load,
            'max_stress': self.max_stress,
            'yield_strength': self.sigma_yield,
            'stress_ratio': self.max_stress / self.sigma_yield if self.sigma_yield > 0 else 0,
            'failure_location': self.failure_location,
            'connected': self.connected,
            'material_pixels': material_count,
            'material_A_count': self.material_A_count,
            'material_B_count': self.material_B_count,
            'total_cost': self.total_cost,
            'efficiency': self.max_load / material_count if material_count > 0 else 0,
            'cost_efficiency': self.max_load / self.total_cost if self.total_cost > 0 else 0,
            'gap_width': self.gap_end_x - self.gap_start_x,
            'platform_height': self.platform_height,
            'deck_level': self.deck_level,
            'critical_position': self.critical_position,
            'capacity_profile': self.capacity_profile.copy() if self.capacity_profile else {},
        }

    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Return detailed metrics from last evaluation."""
        return self.detailed_metrics.copy()

    def visualize(self, show: bool = True) -> Optional[Any]:
        """
        Visualize bridge structure, stress distribution, and deformation.

        Args:
            show: If True, display immediately

        Returns:
            Matplotlib figure object
        """
        if self.current_solution is None:
            print("No solution to visualize. Run evaluate() first.")
            return None

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Bridge structure
        ax = axes[0, 0]
        vis = np.zeros((self.grid_height, self.grid_width, 3))
        vis[:, :] = [0.95, 0.95, 0.95]  # Background
        vis[:self.platform_height, :self.gap_start_x] = [0.4, 0.4, 0.4]  # Left platform
        vis[:self.platform_height, self.gap_end_x:] = [0.4, 0.4, 0.4]   # Right platform
        vis[self.current_solution > 0] = [0.2, 0.4, 0.8]  # Bridge material
        ax.imshow(vis, origin='lower', aspect='equal')
        ax.plot(self.load_x, self.load_y, 'rv', markersize=12)
        ax.set_title('Bridge Structure')
        ax.set_xlabel('x')
        ax.set_ylabel('y')

        # Stress distribution
        ax = axes[0, 1]
        stress = self.solver.get_stress_field()
        masked_stress = np.ma.masked_where(self.current_solution == 0, stress)
        im = ax.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal')
        if self.failure_location:
            ax.plot(self.failure_location[1], self.failure_location[0], 'wx', markersize=12, mew=2)
        ax.set_title(f'Stress Field (max={self.max_stress:.4f})')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        plt.colorbar(im, ax=ax)

        # Deformed shape
        ax = axes[1, 0]
        ux, uy = self.solver.get_displacement_field()
        max_disp = max(np.max(np.abs(ux)), np.max(np.abs(uy)), 1e-10)
        scale = min(self.grid_width, self.grid_height) * 0.1 / max_disp
        Y, X = np.mgrid[0:self.grid_height, 0:self.grid_width]
        material_mask = self.current_solution > 0
        ax.scatter(X[material_mask] + scale * ux[material_mask],
                   Y[material_mask] + scale * uy[material_mask],
                   c='blue', s=3, alpha=0.7)
        ax.contour(self.current_solution, levels=[0.5], colors='lightgray', linestyles='--')
        ax.set_title('Deformed Shape (scaled)')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')

        # Metrics text
        ax = axes[1, 1]
        ax.axis('off')
        metrics = self.get_detailed_metrics()
        text = '\n'.join([
            f"Max Load: {metrics['max_load']:.4f}",
            f"Max Stress: {metrics['max_stress']:.4f}",
            f"Yield Strength: {metrics['yield_strength']:.4f}",
            f"Stress Ratio: {metrics['stress_ratio']:.1%}",
            f"",
            f"Material Pixels: {metrics['material_pixels']}",
            f"Efficiency: {metrics['efficiency']:.4f}",
            f"Connected: {'Yes' if metrics['connected'] else 'No'}",
        ])
        ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace')
        ax.set_title('Results')

        status = 'Connected' if self.connected else 'DISCONNECTED'
        fig.suptitle(f'Bridge Simulation - Max Load: {self.max_load:.3f} ({status})')
        plt.tight_layout()

        if show:
            plt.show()

        return fig

    def get_stress_field(self) -> np.ndarray:
        """Return the stress distribution array."""
        return self.solver.get_stress_field()

    def get_displacement_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return displacement fields (ux, uy)."""
        return self.solver.get_displacement_field()

    def get_platform_mask(self) -> np.ndarray:
        """
        Return mask indicating platform pixels (fixed, not part of design space).

        Platforms occupy:
        - Left platform: x in [0, gap_start_x), y in [0, platform_height)
        - Right platform: x in [gap_end_x, grid_width), y in [0, platform_height)
        """
        mask = np.zeros((self.grid_height, self.grid_width), dtype=bool)
        mask[:self.platform_height, :self.gap_start_x] = True
        mask[:self.platform_height, self.gap_end_x:] = True
        return mask

    def get_design_space_mask(self) -> np.ndarray:
        """
        Return mask indicating valid design space for bridge material.

        Design space includes:
        - Gap region: all y values (hanging structures, piers, arches)
        - Above platforms: for arch and cable structures
        """
        return ~self.get_platform_mask()
