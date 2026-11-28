"""
2D Static Structural Analysis Solver using Direct Stiffness Method.

This module implements a pixelated finite element approach where each material
pixel is connected to its 8 neighbors via spring elements. The solver computes
equilibrium displacements and stress fields for static loading conditions.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from typing import List, Tuple, Optional


class StaticSolver:
    """
    2D pixelated static structural analysis solver.

    Each material pixel has 2 degrees of freedom (x and y displacement).
    Pixels connect to their 8 neighbors via spring elements. The solver
    assembles the global stiffness matrix, applies boundary conditions,
    solves for displacements, and computes the stress field.

    Supports per-pixel material properties for multi-material designs.

    Attributes:
        nx, ny: Grid dimensions
        E: Default Young's modulus (used when E_field not provided)
        sigma_yield: Default yield stress (used when sigma_yield_field not provided)
        rho: Material density for self-weight calculation
        include_self_weight: Whether to include gravitational loading
    """

    def __init__(self, nx: int, ny: int,
                 youngs_modulus: float = 1.0,
                 yield_strength: float = 1.0,
                 density: float = 1.0,
                 include_self_weight: bool = True):
        """
        Initialize solver with grid dimensions and material properties.

        Args:
            nx: Grid width (number of pixels in x direction)
            ny: Grid height (number of pixels in y direction)
            youngs_modulus: Default material stiffness (normalized to 1.0)
            yield_strength: Default stress threshold for failure
            density: Material density for self-weight
            include_self_weight: Include gravitational loading
        """
        self.nx = nx
        self.ny = ny
        self.E = youngs_modulus
        self.sigma_yield = yield_strength
        self.rho = density
        self.include_self_weight = include_self_weight

        # Gravity acts downward (negative y direction)
        self.gravity = -1.0

        # Structure and boundary conditions
        self.structure = None  # Boolean mask of material pixels
        self.support_positions = []  # List of (y, x) tuples for fixed supports

        # Per-pixel material properties (optional)
        self.E_field = None  # Per-pixel Young's modulus
        self.sigma_yield_field = None  # Per-pixel yield strength

        # Results (computed by solve_fast())
        self.displacement_x = None
        self.displacement_y = None
        self.stress_field = None
        self.max_stress = 0.0
        self.max_stress_ratio = 0.0  # stress / yield at failure point
        self.failure_location = None

        # LU factorization (built by factorize())
        self._lu_factorization = None
        self._F_self_weight = None

        # Internal mappings (built during solve)
        self._pixel_to_dof = None
        self._dof_to_pixel = None
        self._n_free_dofs = 0

    def set_structure(self, structure_mask: np.ndarray,
                      E_field: np.ndarray = None,
                      sigma_yield_field: np.ndarray = None) -> None:
        """
        Set the structural material configuration with optional per-pixel properties.

        Args:
            structure_mask: 2D array (ny, nx) where >0 indicates material
            E_field: Optional per-pixel Young's modulus array (ny, nx)
            sigma_yield_field: Optional per-pixel yield strength array (ny, nx)
        """
        if structure_mask.shape != (self.ny, self.nx):
            raise ValueError(f"Structure shape {structure_mask.shape} doesn't match grid ({self.ny}, {self.nx})")
        self.structure = structure_mask > 0

        # Store per-pixel material properties
        if E_field is not None:
            if E_field.shape != (self.ny, self.nx):
                raise ValueError(f"E_field shape {E_field.shape} doesn't match grid ({self.ny}, {self.nx})")
            self.E_field = E_field.copy()
        else:
            self.E_field = None

        if sigma_yield_field is not None:
            if sigma_yield_field.shape != (self.ny, self.nx):
                raise ValueError(f"sigma_yield_field shape {sigma_yield_field.shape} doesn't match grid")
            self.sigma_yield_field = sigma_yield_field.copy()
        else:
            self.sigma_yield_field = None

        self._reset_results()

    def set_supports(self, support_positions: List[Tuple[int, int]]) -> None:
        """
        Define fixed support locations where displacement is zero.

        Args:
            support_positions: List of (y, x) tuples for fixed support pixels
        """
        self.support_positions = list(support_positions)
        self._reset_results()

    def _reset_results(self) -> None:
        """Clear computed results and invalidate factorization."""
        self.displacement_x = None
        self.displacement_y = None
        self.stress_field = None
        self.max_stress = 0.0
        self.max_stress_ratio = 0.0
        self.failure_location = None
        self._lu_factorization = None
        self._F_self_weight = None

    def factorize(self) -> bool:
        """
        Pre-factorize the stiffness matrix for repeated solves with different loads.

        Call this after set_structure() and set_supports() but before solve_fast().
        The LU factorization is reusable for any load vector, reducing each
        subsequent solve from O(n^1.5) to O(n) back-substitution.

        Returns:
            True if factorization succeeded, False if structure is degenerate
        """
        if self.structure is None:
            raise ValueError("Structure not set. Call set_structure() first.")

        if not np.any(self.structure):
            self._lu_factorization = None
            return False

        self._build_dof_mapping()

        if self._n_free_dofs == 0:
            self._lu_factorization = None
            return True

        K = self._build_stiffness_matrix()

        try:
            self._lu_factorization = splu(K.tocsc())
        except Exception:
            self._lu_factorization = None
            return False

        # Pre-compute self-weight load vector (constant across all solves)
        self._F_self_weight = np.zeros(self._n_free_dofs)
        if self.include_self_weight:
            for pixel, dof_i in self._pixel_to_dof.items():
                dof_iy = dof_i + 1
                self._F_self_weight[dof_iy] += self.rho * self.gravity

        return True

    def solve_fast(self, load_y: int, load_x: int, magnitude: float) -> bool:
        """
        Solve using pre-factorized stiffness matrix with a specific point load.

        Must call factorize() first. This avoids rebuilding K and re-factorizing,
        performing only O(n) back-substitution instead of O(n^1.5) full solve.

        Args:
            load_y: Y-coordinate of load application point
            load_x: X-coordinate of load application point
            magnitude: Load magnitude (positive = downward)

        Returns:
            True if structure is stable (max stress < yield), False if failed
        """
        if not np.any(self.structure):
            self.max_stress = float('inf')
            return False

        if self._n_free_dofs == 0:
            self.max_stress = 0.0
            self.displacement_x = np.zeros((self.ny, self.nx))
            self.displacement_y = np.zeros((self.ny, self.nx))
            self.stress_field = np.zeros((self.ny, self.nx))
            return True

        if self._lu_factorization is None:
            self.max_stress = float('inf')
            return False

        # Build load vector: start from pre-computed self-weight
        F = self._F_self_weight.copy()

        # Add external point load
        if magnitude != 0.0 and (load_y, load_x) in self._pixel_to_dof:
            dof_i = self._pixel_to_dof[(load_y, load_x)]
            dof_iy = dof_i + 1
            F[dof_iy] -= magnitude

        # Solve via back-substitution
        try:
            u = self._lu_factorization.solve(F)
            if not np.all(np.isfinite(u)):
                self.max_stress = float('inf')
                return False
        except Exception:
            self.max_stress = float('inf')
            return False

        # Extract displacements and compute stress
        self._extract_displacements(u)
        self._compute_stress_field()

        return self.max_stress_ratio < 1.0

    def solve_with_force_field(self, force_x_field: np.ndarray,
                               force_y_field: np.ndarray) -> bool:
        """
        Solve using pre-factorized stiffness matrix with per-pixel external forces.

        Like solve_fast(), but takes 2D force fields covering the whole grid
        instead of a single point load. Forces at non-material pixels are ignored.

        Sign convention: force_x_field positive = +x (rightward),
        force_y_field positive = +y (upward, opposite of solve_fast's `magnitude`).

        Args:
            force_x_field: (ny, nx) array of x-component external forces.
            force_y_field: (ny, nx) array of y-component external forces.

        Returns:
            True if structure is stable (max stress < yield), False if failed.
        """
        if force_x_field.shape != (self.ny, self.nx) or force_y_field.shape != (self.ny, self.nx):
            raise ValueError("force fields must match grid shape (ny, nx)")

        if not np.any(self.structure):
            self.max_stress = float('inf')
            return False

        if self._n_free_dofs == 0:
            self.max_stress = 0.0
            self.displacement_x = np.zeros((self.ny, self.nx))
            self.displacement_y = np.zeros((self.ny, self.nx))
            self.stress_field = np.zeros((self.ny, self.nx))
            return True

        if self._lu_factorization is None:
            self.max_stress = float('inf')
            return False

        F = self._F_self_weight.copy()

        # Vectorized scatter: pull force values at each free pixel from the 2D
        # force fields, then add into F at the corresponding DOF indices.
        fx_at_free = force_x_field[self._free_ys, self._free_xs]
        fy_at_free = force_y_field[self._free_ys, self._free_xs]
        F[self._free_dofs] += fx_at_free
        F[self._free_dofs + 1] += fy_at_free

        try:
            u = self._lu_factorization.solve(F)
            if not np.all(np.isfinite(u)):
                self.max_stress = float('inf')
                return False
        except Exception:
            self.max_stress = float('inf')
            return False

        self._extract_displacements(u)
        self._compute_stress_field()

        return self.max_stress_ratio < 1.0

    def _build_dof_mapping(self) -> None:
        """
        Build mapping between pixel coordinates and DOF indices.

        Each free (non-support) material pixel has 2 DOFs: x and y displacement.
        Support pixels are constrained (zero displacement) and not included.

        Also builds array-based lookups for vectorized operations:
        - _dof_grid: 2D array mapping (y,x) -> dof_index (-1 for non-free)
        - _support_grid: 2D boolean array of support positions
        - _free_ys, _free_xs: coordinate arrays of free DOF pixels
        - _free_dofs: DOF index array corresponding to _free_ys/_free_xs
        """
        support_set = set(self.support_positions)

        self._pixel_to_dof = {}
        self._dof_to_pixel = []
        dof_idx = 0

        # Build support grid for O(1) array lookups
        self._support_grid = np.zeros((self.ny, self.nx), dtype=bool)
        for sy, sx in self.support_positions:
            self._support_grid[sy, sx] = True

        # Build DOF grid (-1 means not a free DOF)
        self._dof_grid = np.full((self.ny, self.nx), -1, dtype=np.int32)

        # Iterate through all material pixels
        material_positions = np.argwhere(self.structure)

        free_ys = []
        free_xs = []
        free_dofs = []

        for pos in material_positions:
            y, x = int(pos[0]), int(pos[1])
            if (y, x) not in support_set:
                # Free DOF: x-displacement at dof_idx, y-displacement at dof_idx+1
                self._pixel_to_dof[(y, x)] = dof_idx
                self._dof_to_pixel.append((y, x))
                self._dof_grid[y, x] = dof_idx
                free_ys.append(y)
                free_xs.append(x)
                free_dofs.append(dof_idx)
                dof_idx += 2

        self._n_free_dofs = dof_idx

        # Store as arrays for vectorized extraction
        self._free_ys = np.array(free_ys, dtype=np.int32)
        self._free_xs = np.array(free_xs, dtype=np.int32)
        self._free_dofs = np.array(free_dofs, dtype=np.int32)

    def _build_stiffness_matrix(self) -> sparse.csr_matrix:
        """
        Build global stiffness matrix using 8-connected spring model (vectorized).

        Each connection between neighboring pixels is modeled as a spring.
        Diagonal connections have length sqrt(2), cardinal connections have length 1.
        Spring stiffness k = E_avg * A / L, where A is cross-section area (1 for unit pixels)
        and E_avg is the average Young's modulus of the two connected pixels.
        """
        n = self._n_free_dofs
        ys = self._free_ys
        xs = self._free_xs
        dofs = self._free_dofs

        # Get E for all free pixels
        if self.E_field is not None:
            E_i = self.E_field[ys, xs]
        else:
            E_i = np.full(len(ys), self.E)

        # Accumulators for diagonal (self-stiffness)
        k_xx_self = np.zeros(len(ys))
        k_yy_self = np.zeros(len(ys))
        k_xy_self = np.zeros(len(ys))

        # Accumulators for off-diagonal COO entries
        rows = []
        cols = []
        data = []

        # Combined mask: material OR support neighbor
        connected = self.structure | self._support_grid

        # 8 neighbor directions: (dy, dx, length)
        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, np.sqrt(2)), (-1, 1, np.sqrt(2)),
            (1, -1, np.sqrt(2)), (1, 1, np.sqrt(2)),
        ]

        for dy, dx, length in neighbors:
            ny_coord = ys + dy
            nx_coord = xs + dx

            # In-bounds check
            valid = ((ny_coord >= 0) & (ny_coord < self.ny) &
                     (nx_coord >= 0) & (nx_coord < self.nx))

            # Neighbor must be material or support
            valid[valid] &= connected[ny_coord[valid], nx_coord[valid]]

            if not np.any(valid):
                continue

            nys = ny_coord[valid]
            nxs = nx_coord[valid]

            # Compute spring stiffness for valid connections
            # For material neighbors: average E. For support-only: use pixel's E.
            is_mat = self.structure[nys, nxs]

            if self.E_field is not None:
                E_j = np.where(is_mat, self.E_field[nys, nxs], 0.0)
            else:
                E_j = np.where(is_mat, self.E, 0.0)

            E_avg = np.where(is_mat, (E_i[valid] + E_j) / 2.0, E_i[valid])
            k_spring = E_avg / length

            cos_theta = dx / length
            sin_theta = dy / length

            k_xx = k_spring * cos_theta * cos_theta
            k_yy = k_spring * sin_theta * sin_theta
            k_xy = k_spring * cos_theta * sin_theta

            # Add to self-stiffness (all valid connections contribute)
            k_xx_self[valid] += k_xx
            k_yy_self[valid] += k_yy
            k_xy_self[valid] += k_xy

            # Off-diagonal terms: only for free DOF neighbors
            nbr_dof = self._dof_grid[nys, nxs]
            is_free = nbr_dof >= 0

            if np.any(is_free):
                # Get the DOF indices of the source pixels (valid subset, then free subset)
                src_dofs = dofs[valid][is_free]
                dst_dofs = nbr_dof[is_free]

                k_xx_f = k_xx[is_free]
                k_yy_f = k_yy[is_free]
                k_xy_f = k_xy[is_free]

                # 4 entries per connection: (ix,jx), (ix,jy), (iy,jx), (iy,jy)
                src_x = src_dofs
                src_y = src_dofs + 1
                dst_x = dst_dofs
                dst_y = dst_dofs + 1

                rows.append(np.concatenate([src_x, src_x, src_y, src_y]))
                cols.append(np.concatenate([dst_x, dst_y, dst_x, dst_y]))
                data.append(np.concatenate([-k_xx_f, -k_xy_f, -k_xy_f, -k_yy_f]))

        # Build diagonal entries (4 per free pixel)
        dof_x = dofs
        dof_y = dofs + 1
        diag_rows = np.concatenate([dof_x, dof_x, dof_y, dof_y])
        diag_cols = np.concatenate([dof_x, dof_y, dof_x, dof_y])
        diag_data = np.concatenate([k_xx_self, k_xy_self, k_xy_self, k_yy_self])

        # Combine all entries
        if rows:
            all_rows = np.concatenate([diag_rows] + rows)
            all_cols = np.concatenate([diag_cols] + cols)
            all_data = np.concatenate([diag_data] + data)
        else:
            all_rows = diag_rows
            all_cols = diag_cols
            all_data = diag_data

        K = sparse.coo_matrix((all_data, (all_rows, all_cols)), shape=(n, n))
        return K.tocsr()

    def _extract_displacements(self, u: np.ndarray) -> None:
        """
        Extract displacement fields from solution vector using vectorized indexing.

        Args:
            u: Solution vector from sparse solve
        """
        self.displacement_x = np.zeros((self.ny, self.nx))
        self.displacement_y = np.zeros((self.ny, self.nx))

        if len(self._free_dofs) > 0:
            self.displacement_x[self._free_ys, self._free_xs] = u[self._free_dofs]
            self.displacement_y[self._free_ys, self._free_xs] = u[self._free_dofs + 1]

        # Support pixels have zero displacement (already initialized to zero)

    def _compute_stress_field(self) -> None:
        """
        Compute stress field from displacement gradients (vectorized).

        Each spring between two material pixels carries axial stress
        E_avg * strain, where E_avg is the average Young's modulus of the
        two pixels. This matches the stiffness matrix assembly, so both
        endpoints report the same stress for a given spring. The RMS of
        these spring stresses is reported as the per-pixel stress.
        """
        self.stress_field = np.zeros((self.ny, self.nx))

        # Get all material pixel positions
        mat_ys, mat_xs = np.where(self.structure)
        if len(mat_ys) == 0:
            self.max_stress = 0.0
            self.max_stress_ratio = 0.0
            self.failure_location = None
            return

        # Accumulators for RMS stress: sum of squared stresses and neighbor count
        stress_sq_sum = np.zeros(len(mat_ys))
        neighbor_count = np.zeros(len(mat_ys), dtype=np.int32)

        # 8 neighbor directions: (dy, dx, length)
        neighbors = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, np.sqrt(2)), (-1, 1, np.sqrt(2)),
            (1, -1, np.sqrt(2)), (1, 1, np.sqrt(2)),
        ]

        for dy, dx, length in neighbors:
            ny_coord = mat_ys + dy
            nx_coord = mat_xs + dx

            # Mask: in-bounds and neighbor is material
            valid = ((ny_coord >= 0) & (ny_coord < self.ny) &
                     (nx_coord >= 0) & (nx_coord < self.nx))
            valid[valid] &= self.structure[ny_coord[valid], nx_coord[valid]]

            if not np.any(valid):
                continue

            # Compute axial stress for valid pairs
            du_x = (self.displacement_x[ny_coord[valid], nx_coord[valid]] -
                    self.displacement_x[mat_ys[valid], mat_xs[valid]])
            du_y = (self.displacement_y[ny_coord[valid], nx_coord[valid]] -
                    self.displacement_y[mat_ys[valid], mat_xs[valid]])

            cos_theta = dx / length
            sin_theta = dy / length
            axial_strain = (du_x * cos_theta + du_y * sin_theta) / length

            if self.E_field is not None:
                E_src = self.E_field[mat_ys[valid], mat_xs[valid]]
                E_nbr = self.E_field[ny_coord[valid], nx_coord[valid]]
                E_avg = 0.5 * (E_src + E_nbr)
            else:
                E_avg = self.E

            axial_stress_sq = (E_avg * axial_strain) ** 2

            stress_sq_sum[valid] += axial_stress_sq
            neighbor_count[valid] += 1

        # Compute RMS stress where we have neighbors
        has_neighbors = neighbor_count > 0
        local_stress = np.zeros(len(mat_ys))
        local_stress[has_neighbors] = np.sqrt(
            stress_sq_sum[has_neighbors] / neighbor_count[has_neighbors]
        )

        # Write stress field
        self.stress_field[mat_ys, mat_xs] = local_stress

        # Find max stress ratio for failure detection
        if self.sigma_yield_field is not None:
            sigma_yield_local = self.sigma_yield_field[mat_ys, mat_xs]
        else:
            sigma_yield_local = np.full(len(mat_ys), self.sigma_yield)

        # Compute stress ratios (avoid division by zero)
        positive_yield = sigma_yield_local > 0
        stress_ratios = np.zeros(len(mat_ys))
        stress_ratios[positive_yield] = (local_stress[positive_yield] /
                                          sigma_yield_local[positive_yield])

        if np.any(positive_yield):
            max_idx = np.argmax(stress_ratios)
            self.max_stress_ratio = stress_ratios[max_idx]
            self.max_stress = local_stress[max_idx]
            self.failure_location = (int(mat_ys[max_idx]), int(mat_xs[max_idx]))
        else:
            # No yield strength defined - track max stress directly
            max_idx = np.argmax(local_stress)
            self.max_stress = local_stress[max_idx]
            self.max_stress_ratio = 0.0
            self.failure_location = (int(mat_ys[max_idx]), int(mat_xs[max_idx]))

    def get_max_stress(self) -> float:
        """Return maximum stress in the structure."""
        return self.max_stress

    def get_stress_field(self) -> np.ndarray:
        """Return the stress distribution array."""
        if self.stress_field is None:
            return np.zeros((self.ny, self.nx))
        return self.stress_field.copy()

    def get_displacement_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return displacement fields (ux, uy)."""
        if self.displacement_x is None:
            return np.zeros((self.ny, self.nx)), np.zeros((self.ny, self.nx))
        return self.displacement_x.copy(), self.displacement_y.copy()

    def get_self_weight(self) -> float:
        """
        Calculate total self-weight of the structure.

        Returns:
            Total gravitational force on structure pixels
        """
        if not self.include_self_weight or self.structure is None:
            return 0.0
        return float(np.sum(self.structure > 0) * self.rho * abs(self.gravity))
