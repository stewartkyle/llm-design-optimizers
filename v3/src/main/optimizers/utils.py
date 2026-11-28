"""
Shared rasterization utilities for parametric representations.

Used by both GeneticAlgorithm and SimulatedAnnealing to convert
parametric encodings (line segments, NACA airfoils) to pixel arrays.
"""

import numpy as np
from typing import Tuple, List, Dict, Optional


def get_thickness_range(grid_shape: Tuple[int, int],
                        overrides: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """Return scaled thickness bounds for parametric bridge line segments.

    Calibrated so the historical 128x64 ranges are preserved (base=1.0):
    spanning lines pick from {3,4}, support lines pick from {1,2,3}, mutation
    step is +/-1, and thickness is clipped to [1,5]. All bounds scale linearly
    with min(grid_height, grid_width) so the same fraction of the grid is
    occupied at higher resolutions.

    All max values are inclusive. Optional `overrides` dict overrides any key.
    """
    h, w = grid_shape
    base = min(h, w) / 64.0
    defaults = {
        'support_min': max(1, round(1 * base)),
        'support_max': max(2, round(3 * base)),
        'spanning_min': max(2, round(3 * base)),
        'spanning_max': max(3, round(4 * base)),
        'mutation_clip_min': 1,
        'mutation_clip_max': max(5, round(5 * base)),
        'mutation_step': max(1, round(1 * base)),
        'new_line_min': max(1, round(1 * base)),
        'new_line_max': max(2, round(5 * base)),
    }
    if overrides:
        for k, v in overrides.items():
            if v is not None and k in defaults:
                defaults[k] = int(v)
    return defaults


def bresenham_line(y1: int, x1: int, y2: int, x2: int) -> List[Tuple[int, int]]:
    """Bresenham's line algorithm. Returns list of (y, x) coordinates."""
    points = []

    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    x, y = x1, y1

    while True:
        points.append((y, x))

        if x == x2 and y == y2:
            break

        e2 = 2 * err

        if e2 > -dy:
            err -= dy
            x += sx

        if e2 < dx:
            err += dx
            y += sy

    return points


def rasterize_bridge_lines(lines: List[Dict], grid_shape: Tuple[int, int],
                           gap_fraction: Tuple[float, float]) -> np.ndarray:
    """
    Rasterize line segments to pixel array for bridge.

    Lines are defined in normalized coordinates (0-1) and mapped to
    the valid design space (gap region only). Platform regions are
    excluded to ensure valid bridge designs.
    """
    height, width = grid_shape
    pixels = np.zeros(grid_shape, dtype=np.int32)

    gap_start = int(gap_fraction[0] * width)
    gap_end = int(gap_fraction[1] * width)
    platform_height = max(int(0.2 * height), 2)

    x_min = gap_start
    x_max = gap_end - 1
    x_range = max(x_max - x_min, 1)
    y_range = max(height - 1, 1)

    for line in lines:
        # Map normalized coords: x to gap region, y to [0, height-1]
        x1 = int(x_min + line['x1'] * x_range)
        x2 = int(x_min + line['x2'] * x_range)
        y1 = int(line['y1'] * y_range)
        y2 = int(line['y2'] * y_range)

        # Clamp to valid range
        x1 = np.clip(x1, 0, width - 1)
        x2 = np.clip(x2, 0, width - 1)
        y1 = np.clip(y1, 0, height - 1)
        y2 = np.clip(y2, 0, height - 1)

        line_pixels = bresenham_line(y1, x1, y2, x2)

        thickness = line['thickness']
        material = line['material']
        # Asymmetric brush so thickness N produces an N-pixel-wide line
        # (symmetric `thickness // 2` made even N indistinguishable from N+1).
        half_lo = (thickness - 1) // 2
        half_hi = thickness // 2

        for py, px in line_pixels:
            for dy in range(-half_lo, half_hi + 1):
                for dx in range(-half_lo, half_hi + 1):
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        in_left_platform = (ny < platform_height) and (nx < gap_start)
                        in_right_platform = (ny < platform_height) and (nx >= gap_end)
                        if in_left_platform or in_right_platform:
                            continue
                        if pixels[ny, nx] < material:
                            pixels[ny, nx] = material

    return pixels


def fill_polygon(pixels: np.ndarray, poly_y: np.ndarray, poly_x: np.ndarray) -> None:
    """Fill a polygon defined by vertex coordinates using scanline algorithm."""
    height, width = pixels.shape

    if len(poly_y) < 3:
        return

    min_y = max(0, int(np.min(poly_y)))
    max_y = min(height - 1, int(np.max(poly_y)))

    for y in range(min_y, max_y + 1):
        intersections = []
        n = len(poly_y)

        for i in range(n):
            j = (i + 1) % n
            y1, y2 = poly_y[i], poly_y[j]
            x1, x2 = poly_x[i], poly_x[j]

            if y1 == y2:
                continue

            if min(y1, y2) <= y < max(y1, y2):
                x_intersect = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                intersections.append(x_intersect)

        intersections.sort()

        for i in range(0, len(intersections) - 1, 2):
            x_start = max(0, int(np.floor(intersections[i])))
            x_end = min(width - 1, int(np.ceil(intersections[i + 1])))

            for x in range(x_start, x_end + 1):
                pixels[y, x] = 1


def rasterize_naca(params: Dict, grid_shape: Tuple[int, int]) -> np.ndarray:
    """
    Rasterize NACA 4-digit airfoil to pixel array.

    Uses NACA 4-digit formulas to generate airfoil coordinates,
    then fills the resulting polygon.
    """
    height, width = grid_shape
    pixels = np.zeros(grid_shape, dtype=np.int32)

    m = params['max_camber']
    p = params['camber_position']
    t = params['max_thickness']
    chord_frac = params['chord_fraction']
    center_y_frac = params['center_y']
    aoa = params['angle_of_attack']

    chord = int(chord_frac * width)
    center_x = width // 4
    center_y = int(center_y_frac * height)

    n_points = max(chord, 50)
    x_normalized = np.linspace(0, 1, n_points)

    # NACA thickness distribution
    yt = 5 * t * (0.2969 * np.sqrt(x_normalized)
                  - 0.1260 * x_normalized
                  - 0.3516 * x_normalized**2
                  + 0.2843 * x_normalized**3
                  - 0.1015 * x_normalized**4)

    # Camber line
    yc = np.zeros_like(x_normalized)
    dyc_dx = np.zeros_like(x_normalized)

    if m > 0 and p > 0:
        mask_front = x_normalized <= p
        yc[mask_front] = (m / p**2) * (2 * p * x_normalized[mask_front] - x_normalized[mask_front]**2)
        dyc_dx[mask_front] = (2 * m / p**2) * (p - x_normalized[mask_front])

        mask_back = x_normalized > p
        yc[mask_back] = (m / (1 - p)**2) * ((1 - 2*p) + 2*p*x_normalized[mask_back] - x_normalized[mask_back]**2)
        dyc_dx[mask_back] = (2 * m / (1 - p)**2) * (p - x_normalized[mask_back])

    theta = np.arctan(dyc_dx)

    x_upper = x_normalized - yt * np.sin(theta)
    y_upper = yc + yt * np.cos(theta)
    x_lower = x_normalized + yt * np.sin(theta)
    y_lower = yc - yt * np.cos(theta)

    x_upper *= chord
    y_upper *= chord
    x_lower *= chord
    y_lower *= chord

    # Negate so positive aoa = nose up (LE above TE) per standard aero
    # convention. Without the negation, CCW rotation around the LE (origin)
    # lifts the TE for positive aoa, producing a nose-down attitude and
    # the wrong sign of lift in the LBM solver.
    aoa_rad = np.radians(-aoa)
    cos_a, sin_a = np.cos(aoa_rad), np.sin(aoa_rad)

    def rotate(x, y):
        return (x * cos_a - y * sin_a, x * sin_a + y * cos_a)

    x_upper_rot, y_upper_rot = rotate(x_upper, y_upper)
    x_lower_rot, y_lower_rot = rotate(x_lower, y_lower)

    x_upper_final = (center_x + x_upper_rot).astype(int)
    y_upper_final = (center_y + y_upper_rot).astype(int)
    x_lower_final = (center_x + x_lower_rot).astype(int)
    y_lower_final = (center_y + y_lower_rot).astype(int)

    poly_x = np.concatenate([x_upper_final, x_lower_final[::-1]])
    poly_y = np.concatenate([y_upper_final, y_lower_final[::-1]])

    fill_polygon(pixels, poly_y, poly_x)

    return pixels
