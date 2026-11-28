"""
Bridge Simulation Visualization Demo

Demonstrates visualization capabilities for the static structural analysis simulation.
Generates sample bridge designs showcasing:
- Floor-level deck geometry
- Ground surface with piers
- Traveling load evaluation
- Two-material designs

Usage:
    cd v3
    source venv/bin/activate
    python demos/bridge/demo_visualizations.py

Output:
    All figures saved to demos/bridge/output/
"""

import sys
import os

# Add src/main to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, os.path.join(project_root, 'src', 'main'))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless operation
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from simulations import BridgeSimulation
from simulations.bridge_optimizer import BridgeOptimizer

# Output directory (relative to this script)
OUTPUT_DIR = os.path.join(script_dir, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_flat_beam(sim, thickness=3):
    """Create a simple flat beam spanning the gap at deck level."""
    bridge = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    deck_y = sim.deck_level
    # Beam spans the gap region
    bridge[deck_y:deck_y+thickness, sim.gap_start_x:sim.gap_end_x] = 1
    return bridge


def create_filled_arch(sim, arch_height=8, thickness=2):
    """Create a filled parabolic arch rising above deck level."""
    bridge = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    gap_width = sim.gap_end_x - sim.gap_start_x
    deck_y = sim.deck_level

    for x in range(sim.gap_start_x, sim.gap_end_x):
        # Parabolic arch rising above deck
        x_rel = (x - sim.gap_start_x) / gap_width
        arch_y = int(4 * arch_height * x_rel * (1 - x_rel))
        # Fill from deck level up to arch curve
        bridge[deck_y:deck_y + arch_y + thickness, x] = 1

    return bridge


def create_beam_with_pier(sim, beam_thickness=3, pier_width=4):
    """Create a beam with a center pier to ground.

    Note: Thicker deck and wider pier reduce stress concentration at the
    deck-pier junction, which is exaggerated in the pixelated spring model.
    """
    bridge = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    deck_y = sim.deck_level

    # Deck beam spanning the gap
    bridge[deck_y:deck_y+beam_thickness, sim.gap_start_x:sim.gap_end_x] = 1

    # Center pier from ground to deck
    center_x = (sim.gap_start_x + sim.gap_end_x) // 2
    pier_start_x = center_x - pier_width // 2
    bridge[0:deck_y+beam_thickness, pier_start_x:pier_start_x+pier_width] = 1

    return bridge


def create_hanging_structure(sim, deck_thickness=2, hang_depth=4):
    """Create a beam with hanging truss elements below deck."""
    bridge = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    deck_y = sim.deck_level

    # Main deck at deck level
    bridge[deck_y:deck_y+deck_thickness, sim.gap_start_x:sim.gap_end_x] = 1

    # Hanging elements below deck (triangular truss pattern)
    gap_width = sim.gap_end_x - sim.gap_start_x
    for x in range(sim.gap_start_x, sim.gap_end_x):
        x_rel = (x - sim.gap_start_x) / gap_width
        # Triangular profile - deeper at center
        hang_y = int(hang_depth * 4 * x_rel * (1 - x_rel))
        if hang_y > 0 and deck_y - hang_y >= 0:
            bridge[deck_y-hang_y:deck_y, x] = 1

    return bridge


def create_mixed_material_bridge(sim, beam_thickness=3):
    """Create a bridge using both materials - B in high-stress center region."""
    bridge = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    deck_y = sim.deck_level
    gap_width = sim.gap_end_x - sim.gap_start_x

    # Material A (value=1) for outer portions
    # Material B (value=2) for center high-stress region
    for x in range(sim.gap_start_x, sim.gap_end_x):
        x_rel = (x - sim.gap_start_x) / gap_width
        # Use Material B in the center 40%
        if 0.3 <= x_rel <= 0.7:
            bridge[deck_y:deck_y+beam_thickness, x] = 2  # Material B
        else:
            bridge[deck_y:deck_y+beam_thickness, x] = 1  # Material A

    return bridge


def plot_bridge_stress(sim, bridge, title="Bridge Stress Distribution"):
    """Create a detailed visualization of bridge under load."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Run evaluation
    max_load = sim.evaluate(bridge)
    metrics = sim.get_detailed_metrics()

    # 1. Bridge structure with material colors
    ax = axes[0, 0]
    vis = np.zeros((sim.grid_height, sim.grid_width, 3))
    vis[:, :] = [0.95, 0.95, 0.95]  # Background
    # Platforms
    vis[:sim.platform_height, :sim.gap_start_x] = [0.4, 0.4, 0.4]
    vis[:sim.platform_height, sim.gap_end_x:] = [0.4, 0.4, 0.4]
    # Ground surface in gap (light brown)
    vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]
    # Material A (blue)
    vis[bridge == 1] = [0.2, 0.4, 0.8]
    # Material B (red)
    vis[bridge == 2] = [0.8, 0.2, 0.2]
    ax.imshow(vis, origin='lower', aspect='equal')

    # Mark critical load position
    if metrics['critical_position'] is not None:
        crit_x = metrics['critical_position']
        # Find deck surface at critical position
        column = bridge[:, crit_x]
        material_rows = np.where(column > 0)[0]
        if len(material_rows) > 0:
            crit_y = material_rows[-1]
            ax.plot(crit_x, crit_y, 'rv', markersize=12, label='Critical point')
            ax.legend()

    ax.axhline(y=sim.deck_level, color='green', linestyle='--', alpha=0.5, label='Deck level')
    ax.set_title('Bridge Structure (Blue=A, Red=B)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # 2. Stress distribution
    ax = axes[0, 1]
    stress = sim.solver.get_stress_field()
    masked_stress = np.ma.masked_where(bridge == 0, stress)
    im = ax.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal')
    if sim.failure_location:
        ax.plot(sim.failure_location[1], sim.failure_location[0], 'wx',
                markersize=12, mew=2, label='Max stress')
        ax.legend()
    ax.set_title(f'Stress Field (max={sim.max_stress:.4f})')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.colorbar(im, ax=ax)

    # 3. Deformation visualization
    ax = axes[0, 2]
    disp_x, disp_y = sim.solver.get_displacement_field()

    # Create visualization showing original and deformed shape
    vis_deform = np.zeros((sim.grid_height, sim.grid_width, 3))
    vis_deform[:, :] = [0.95, 0.95, 0.95]  # Background
    vis_deform[:sim.platform_height, :sim.gap_start_x] = [0.5, 0.5, 0.5]
    vis_deform[:sim.platform_height, sim.gap_end_x:] = [0.5, 0.5, 0.5]
    # Original structure (light gray)
    vis_deform[bridge > 0] = [0.8, 0.8, 0.8]
    ax.imshow(vis_deform, origin='lower', aspect='equal')

    # Find structure pixels and plot displacement vectors
    struct_y, struct_x = np.where(bridge > 0)
    if len(struct_x) > 0 and len(struct_y) > 0:
        # Get displacement at structure pixels
        u_x = disp_x[struct_y, struct_x]
        u_y = disp_y[struct_y, struct_x]

        # Scale displacement for visibility (moderate exaggeration)
        max_disp = max(np.max(np.abs(u_x)), np.max(np.abs(u_y)), 1e-10)
        scale = 2.0 / max_disp  # Scale to make max displacement visible

        # Subsample heavily for cleaner quiver plot
        arrow_step = max(1, len(struct_x) // 30)
        ax.quiver(struct_x[::arrow_step], struct_y[::arrow_step],
                  u_x[::arrow_step] * scale, u_y[::arrow_step] * scale,
                  color='blue', alpha=0.7, scale=1, scale_units='xy')

        # Show deformed shape outline (dense sampling)
        deformed_x = struct_x + u_x * scale
        deformed_y = struct_y + u_y * scale
        scatter_step = max(1, len(struct_x) // 200)
        ax.scatter(deformed_x[::scatter_step], deformed_y[::scatter_step], c='red', s=2, alpha=0.5, label='Deformed')

    # Mark critical load position
    crit_x = metrics['critical_position']
    if crit_x is not None:
        column = bridge[:, crit_x]
        material_rows = np.where(column > 0)[0]
        if len(material_rows) > 0:
            crit_y = material_rows[-1]
            ax.plot(crit_x, crit_y, 'rv', markersize=12, label='Critical point')

    ax.set_title(f'Deformation at Critical Point (x={crit_x})\nMax disp: {np.max(np.abs(disp_y)):.2e}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # 4. Capacity profile (traveling load)
    ax = axes[1, 0]
    if metrics['capacity_profile']:
        x_vals = sorted(metrics['capacity_profile'].keys())
        y_vals = [metrics['capacity_profile'][x] for x in x_vals]
        ax.plot(x_vals, y_vals, 'b-', linewidth=2)
        ax.axhline(y=max_load, color='r', linestyle='--', label=f'Min capacity: {max_load:.4f}')
        if metrics['critical_position']:
            ax.axvline(x=metrics['critical_position'], color='g', linestyle=':', label='Critical position')
        ax.set_xlabel('Load position (x)')
        ax.set_ylabel('Capacity')
        ax.set_title('Capacity Profile (Traveling Load)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No capacity data', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Capacity Profile')

    # 5. Stress ratio field (stress / yield strength)
    ax = axes[1, 1]
    # Calculate stress ratio manually from stress field and yield strength field
    stress_ratio = np.zeros_like(stress)
    if sim.solver.sigma_yield_field is not None:
        # Use per-pixel yield strength
        yield_field = sim.solver.sigma_yield_field
        nonzero_yield = yield_field > 0
        stress_ratio[nonzero_yield] = stress[nonzero_yield] / yield_field[nonzero_yield]
    else:
        # Use uniform yield strength
        stress_ratio = stress / sim.sigma_yield

    masked_ratio = np.ma.masked_where(bridge == 0, stress_ratio)
    max_ratio = np.max(stress_ratio[bridge > 0]) if np.any(bridge > 0) else 0
    im2 = ax.imshow(masked_ratio, cmap='RdYlGn_r', origin='lower', aspect='equal',
                    vmin=0, vmax=1.5)
    ax.set_title(f'Stress Ratio (stress/yield)\nmax={max_ratio:.3f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.colorbar(im2, ax=ax)

    # 6. Metrics
    ax = axes[1, 2]
    ax.axis('off')
    text = '\n'.join([
        f"Maximum Load (min capacity): {metrics['max_load']:.4f}",
        f"Maximum Stress: {metrics['max_stress']:.4f}",
        f"Critical Position: x={metrics['critical_position']}",
        f"",
        f"Material A Pixels: {metrics['material_A_count']}",
        f"Material B Pixels: {metrics['material_B_count']}",
        f"Total Cost: {metrics['total_cost']:.1f}",
        f"",
        f"Efficiency (load/pixels): {metrics['efficiency']:.6f}",
        f"Cost Efficiency (load/cost): {metrics['cost_efficiency']:.6f}",
        f"Connected: {'Yes' if metrics['connected'] else 'No'}",
        f"",
        f"Deck Level: y={metrics['deck_level']}",
        f"Gap Width: {metrics['gap_width']} pixels",
    ])
    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    ax.set_title('Results')

    fig.suptitle(f'{title} - Rating: {max_load:.4f}')
    plt.tight_layout()

    return fig, metrics


def plot_comparison(sim, designs, title="Bridge Design Comparison"):
    """Compare multiple bridge designs side by side."""
    n = len(designs)
    fig, axes = plt.subplots(3, n, figsize=(5*n, 12))

    if n == 1:
        axes = axes.reshape(-1, 1)

    results = []
    for i, (name, bridge) in enumerate(designs):
        max_load = sim.evaluate(bridge)
        metrics = sim.get_detailed_metrics()
        results.append((name, max_load, metrics))

        # Structure
        ax = axes[0, i]
        vis = np.zeros((sim.grid_height, sim.grid_width, 3))
        vis[:, :] = [0.95, 0.95, 0.95]
        vis[:sim.platform_height, :sim.gap_start_x] = [0.5, 0.5, 0.5]
        vis[:sim.platform_height, sim.gap_end_x:] = [0.5, 0.5, 0.5]
        vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]  # Ground
        vis[bridge == 1] = [0.2, 0.4, 0.8]  # Material A
        vis[bridge == 2] = [0.8, 0.2, 0.2]  # Material B
        ax.imshow(vis, origin='lower', aspect='equal')
        ax.set_title(f'{name}')
        ax.set_xlabel('x')
        ax.set_ylabel('y')

        # Stress
        ax = axes[1, i]
        stress = sim.solver.get_stress_field()
        masked_stress = np.ma.masked_where(bridge == 0, stress)
        im = ax.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal')
        ax.set_title(f'Stress (max={metrics["max_stress"]:.3f})')
        plt.colorbar(im, ax=ax)

        # Metrics bar
        ax = axes[2, i]
        metric_names = ['Rating', 'Cost\nEfficiency\n(x100)', 'Total\nCost\n(/10)']
        metric_values = [
            metrics['max_load'],
            metrics['cost_efficiency'] * 100,
            metrics['total_cost'] / 10
        ]
        colors = ['green', 'blue', 'orange']
        bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.7)
        ax.set_ylabel('Value')
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9)

    fig.suptitle(title)
    plt.tight_layout()

    return fig, results


def create_traveling_load_animation(sim, bridge, filename, load_magnitude=None, step=2):
    """
    Create animation of traveling load across bridge.

    Shows:
    - Bridge structure with load position marker
    - Stress field updating as load moves
    - Capacity profile with current position highlighted
    - Current metrics at each position

    Args:
        sim: BridgeSimulation instance
        bridge: Bridge pixel array
        filename: Output filename (should end in .gif)
        load_magnitude: Load magnitude for visualization. If None, uses 0.5 * min_capacity.
        step: Sample every Nth pixel position (default 2)
    """
    # First run evaluate to get the capacity profile
    max_load = sim.evaluate(bridge)
    metrics = sim.get_detailed_metrics()
    capacity_profile = metrics['capacity_profile']

    if not capacity_profile:
        print("    Warning: No capacity profile - cannot create animation")
        return None

    # Determine load magnitude (use 0.5 * min capacity for safe visualization)
    if load_magnitude is None:
        load_magnitude = 0.5 * max_load

    # Build material fields once
    E_field = np.zeros_like(bridge, dtype=float)
    sigma_yield_field = np.zeros_like(bridge, dtype=float)
    mask_A = bridge == 1
    mask_B = bridge == 2
    mask_any = bridge > 0

    if np.any(mask_B):
        E_field[mask_A] = sim.MATERIAL_A['E']
        E_field[mask_B] = sim.MATERIAL_B['E']
        sigma_yield_field[mask_A] = sim.MATERIAL_A['yield']
        sigma_yield_field[mask_B] = sim.MATERIAL_B['yield']
    else:
        E_field[mask_any] = sim.E
        sigma_yield_field[mask_any] = sim.sigma_yield

    # Set up solver once
    sim.solver.set_structure(bridge, E_field=E_field, sigma_yield_field=sigma_yield_field)
    all_supports = sim._get_all_supports(bridge)
    sim.solver.set_supports(all_supports)
    sim.solver.factorize()

    # Get load positions (sample every step pixels)
    load_positions = list(range(sim.gap_start_x, sim.gap_end_x, step))
    if not load_positions:
        print("    Warning: No load positions - cannot create animation")
        return None

    # Pre-compute deck surface positions
    deck_positions = {}
    for x in load_positions:
        y = sim._find_deck_surface(bridge, x)
        if y is not None:
            deck_positions[x] = y

    # Filter to only positions with material
    load_positions = [x for x in load_positions if x in deck_positions]

    if not load_positions:
        print("    Warning: No valid load positions - cannot create animation")
        return None

    # Capacity profile data
    x_vals = sorted(capacity_profile.keys())
    y_vals = [capacity_profile[x] for x in x_vals]

    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Static bridge visualization (background)
    vis = np.zeros((sim.grid_height, sim.grid_width, 3))
    vis[:, :] = [0.95, 0.95, 0.95]  # Background
    vis[:sim.platform_height, :sim.gap_start_x] = [0.4, 0.4, 0.4]  # Left platform
    vis[:sim.platform_height, sim.gap_end_x:] = [0.4, 0.4, 0.4]   # Right platform
    vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]     # Ground
    vis[bridge == 1] = [0.2, 0.4, 0.8]  # Material A
    vis[bridge == 2] = [0.8, 0.2, 0.2]  # Material B

    # Initialize plots
    ax1 = axes[0, 0]
    ax1.imshow(vis, origin='lower', aspect='equal')
    ax1.axhline(y=sim.deck_level, color='green', linestyle='--', alpha=0.3)
    load_marker, = ax1.plot([], [], 'rv', markersize=15)
    ax1.set_title('Bridge + Load Position')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')

    ax2 = axes[0, 1]
    # Initialize stress image with masked array
    initial_stress = np.zeros((sim.grid_height, sim.grid_width))
    masked_stress = np.ma.masked_where(bridge == 0, initial_stress)
    stress_im = ax2.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal',
                           vmin=0, vmax=sim.sigma_yield * 0.5)
    cbar = plt.colorbar(stress_im, ax=ax2)
    cbar.set_label('Stress')
    ax2.set_title('Stress Field')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')

    ax3 = axes[1, 0]
    ax3.plot(x_vals, y_vals, 'b-', linewidth=2, label='Capacity')
    ax3.axhline(y=max_load, color='r', linestyle='--', alpha=0.5, label=f'Min: {max_load:.3f}')
    position_line = ax3.axvline(x=load_positions[0], color='g', linestyle='-', linewidth=2, label='Current pos')
    ax3.set_xlabel('Load position (x)')
    ax3.set_ylabel('Capacity')
    ax3.set_title('Capacity Profile')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(sim.gap_start_x - 2, sim.gap_end_x + 2)

    ax4 = axes[1, 1]
    ax4.axis('off')
    metrics_text = ax4.text(0.1, 0.9, '', transform=ax4.transAxes, fontsize=11,
                            verticalalignment='top', fontfamily='monospace')
    ax4.set_title('Current Metrics')

    fig.suptitle('Traveling Load Animation', fontsize=14)
    plt.tight_layout()

    # Track min capacity seen so far
    min_seen = [float('inf')]

    def init():
        load_marker.set_data([], [])
        position_line.set_xdata([load_positions[0]])
        metrics_text.set_text('')
        return load_marker, stress_im, position_line, metrics_text

    def update(frame):
        load_x = load_positions[frame]
        load_y = deck_positions[load_x]

        # Solve for this load position
        sim.solver.solve_fast(load_y, load_x, load_magnitude)

        # Get stress field
        stress = sim.solver.get_stress_field()
        masked_stress = np.ma.masked_where(bridge == 0, stress)

        # Update load marker
        load_marker.set_data([load_x], [load_y])

        # Update stress image
        stress_im.set_array(masked_stress)

        # Update position line on capacity profile
        position_line.set_xdata([load_x, load_x])

        # Get capacity at this position
        capacity_at_pos = capacity_profile.get(load_x, capacity_profile.get(
            min(capacity_profile.keys(), key=lambda k: abs(k - load_x)), 0))

        # Update min seen
        if capacity_at_pos < min_seen[0]:
            min_seen[0] = capacity_at_pos

        # Update metrics text
        text = '\n'.join([
            f"Load Position: x={load_x}",
            f"Load Y: y={load_y}",
            f"",
            f"Applied Load: {load_magnitude:.4f}",
            f"Max Stress: {sim.solver.get_max_stress():.4f}",
            f"",
            f"Capacity at position: {capacity_at_pos:.4f}",
            f"Min capacity (overall): {max_load:.4f}",
            f"Min capacity (so far): {min_seen[0]:.4f}",
            f"",
            f"Frame: {frame + 1}/{len(load_positions)}",
        ])
        metrics_text.set_text(text)

        return load_marker, stress_im, position_line, metrics_text

    # Create animation
    anim = FuncAnimation(fig, update, init_func=init, frames=len(load_positions),
                         interval=200, blit=False)

    # Save as GIF
    writer = PillowWriter(fps=5)
    anim.save(filename, writer=writer)
    plt.close(fig)

    return anim


def create_deformation_animation(sim, bridge, filename, load_magnitude=None, step=2):
    """
    Create animation showing bridge deformation as load travels across.

    Shows:
    - Bridge structure with original shape (gray) and deformed shape (colored)
    - Displacement vectors
    - Load position marker
    - Current metrics

    Args:
        sim: BridgeSimulation instance
        bridge: Bridge pixel array
        filename: Output filename (should end in .gif)
        load_magnitude: Load magnitude for visualization. If None, uses 0.5 * min_capacity.
        step: Sample every Nth pixel position (default 2)
    """
    # First run evaluate to get the capacity profile and min capacity
    max_load = sim.evaluate(bridge)
    metrics = sim.get_detailed_metrics()
    capacity_profile = metrics['capacity_profile']

    if not capacity_profile:
        print("    Warning: No capacity profile - cannot create animation")
        return None

    # Determine load magnitude (use 0.5 * min capacity for safe visualization)
    if load_magnitude is None:
        load_magnitude = 0.5 * max_load

    # Build material fields once
    E_field = np.zeros_like(bridge, dtype=float)
    sigma_yield_field = np.zeros_like(bridge, dtype=float)
    mask_A = bridge == 1
    mask_B = bridge == 2
    mask_any = bridge > 0

    if np.any(mask_B):
        E_field[mask_A] = sim.MATERIAL_A['E']
        E_field[mask_B] = sim.MATERIAL_B['E']
        sigma_yield_field[mask_A] = sim.MATERIAL_A['yield']
        sigma_yield_field[mask_B] = sim.MATERIAL_B['yield']
    else:
        E_field[mask_any] = sim.E
        sigma_yield_field[mask_any] = sim.sigma_yield

    # Set up solver once
    sim.solver.set_structure(bridge, E_field=E_field, sigma_yield_field=sigma_yield_field)
    all_supports = sim._get_all_supports(bridge)
    sim.solver.set_supports(all_supports)
    sim.solver.factorize()

    # Get load positions (sample every step pixels)
    load_positions = list(range(sim.gap_start_x, sim.gap_end_x, step))
    if not load_positions:
        print("    Warning: No load positions - cannot create animation")
        return None

    # Pre-compute deck surface positions
    deck_positions = {}
    for x in load_positions:
        y = sim._find_deck_surface(bridge, x)
        if y is not None:
            deck_positions[x] = y

    # Filter to only positions with material
    load_positions = [x for x in load_positions if x in deck_positions]

    if not load_positions:
        print("    Warning: No valid load positions - cannot create animation")
        return None

    # Get structure pixel coordinates once
    struct_y, struct_x = np.where(bridge > 0)
    if len(struct_x) == 0:
        print("    Warning: No structure pixels - cannot create animation")
        return None

    # Subsample for visualization (separate for arrows vs scatter)
    n_pixels = len(struct_x)
    arrow_step = max(1, n_pixels // 30)    # Sparse arrows
    scatter_step = max(1, n_pixels // 200)  # Dense scatter points

    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Static background for deformation plot
    vis_bg = np.zeros((sim.grid_height, sim.grid_width, 3))
    vis_bg[:, :] = [0.95, 0.95, 0.95]  # Background
    vis_bg[:sim.platform_height, :sim.gap_start_x] = [0.5, 0.5, 0.5]  # Left platform
    vis_bg[:sim.platform_height, sim.gap_end_x:] = [0.5, 0.5, 0.5]   # Right platform
    vis_bg[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]     # Ground
    # Original structure in light gray
    vis_bg[bridge > 0] = [0.8, 0.8, 0.8]

    # Initialize plots
    # Top left: Deformation visualization
    ax1 = axes[0, 0]
    ax1.imshow(vis_bg, origin='lower', aspect='equal')
    load_marker1, = ax1.plot([], [], 'rv', markersize=15, label='Load')
    # Deformed shape scatter (will be updated)
    deformed_scatter = ax1.scatter([], [], c='red', s=2, alpha=0.5)
    # Quiver for displacement vectors (sparse)
    quiver = ax1.quiver(struct_x[::arrow_step], struct_y[::arrow_step],
                        np.zeros(len(struct_x[::arrow_step])),
                        np.zeros(len(struct_y[::arrow_step])),
                        color='blue', alpha=0.7, scale=1, scale_units='xy')
    ax1.set_title('Deformation')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.legend(loc='upper right')

    # Top right: Vertical displacement profile along deck
    ax2 = axes[0, 1]
    ax2.set_xlim(sim.gap_start_x - 2, sim.gap_end_x + 2)
    disp_line, = ax2.plot([], [], 'b-', linewidth=2, label='Vertical disp')
    load_marker2 = ax2.axvline(x=load_positions[0], color='r', linestyle='-', linewidth=2, label='Load pos')
    ax2.set_xlabel('x position')
    ax2.set_ylabel('Vertical displacement')
    ax2.set_title('Displacement Profile Along Deck')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    # Bottom left: Bridge structure with load position
    ax3 = axes[1, 0]
    vis_struct = np.zeros((sim.grid_height, sim.grid_width, 3))
    vis_struct[:, :] = [0.95, 0.95, 0.95]
    vis_struct[:sim.platform_height, :sim.gap_start_x] = [0.4, 0.4, 0.4]
    vis_struct[:sim.platform_height, sim.gap_end_x:] = [0.4, 0.4, 0.4]
    vis_struct[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]
    vis_struct[bridge == 1] = [0.2, 0.4, 0.8]
    vis_struct[bridge == 2] = [0.8, 0.2, 0.2]
    ax3.imshow(vis_struct, origin='lower', aspect='equal')
    load_marker3, = ax3.plot([], [], 'rv', markersize=15)
    ax3.axhline(y=sim.deck_level, color='green', linestyle='--', alpha=0.3)
    ax3.set_title('Bridge Structure + Load Position')
    ax3.set_xlabel('x')
    ax3.set_ylabel('y')

    # Bottom right: Metrics
    ax4 = axes[1, 1]
    ax4.axis('off')
    metrics_text = ax4.text(0.1, 0.9, '', transform=ax4.transAxes, fontsize=11,
                            verticalalignment='top', fontfamily='monospace')
    ax4.set_title('Current Metrics')

    fig.suptitle('Bridge Deformation Animation (Traveling Load)', fontsize=14)
    plt.tight_layout()

    # Pre-compute a reference scale factor based on first position
    sim.solver.solve_fast(deck_positions[load_positions[0]], load_positions[0], load_magnitude)
    disp_x_ref, disp_y_ref = sim.solver.get_displacement_field()
    max_disp_ref = max(np.max(np.abs(disp_x_ref)), np.max(np.abs(disp_y_ref)), 1e-10)
    scale_factor = 2.0 / max_disp_ref  # Fixed scale for consistent visualization

    def init():
        load_marker1.set_data([], [])
        load_marker3.set_data([], [])
        deformed_scatter.set_offsets(np.c_[[], []])
        disp_line.set_data([], [])
        metrics_text.set_text('')
        return load_marker1, load_marker3, deformed_scatter, quiver, disp_line, metrics_text

    def update(frame):
        load_x = load_positions[frame]
        load_y = deck_positions[load_x]

        # Solve for this load position
        sim.solver.solve_fast(load_y, load_x, load_magnitude)

        # Get displacement field
        disp_x, disp_y = sim.solver.get_displacement_field()

        # Get displacement at structure pixels
        u_x = disp_x[struct_y, struct_x]
        u_y = disp_y[struct_y, struct_x]

        # Update load markers
        load_marker1.set_data([load_x], [load_y])
        load_marker3.set_data([load_x], [load_y])

        # Update deformed shape (dense scatter)
        deformed_x = struct_x + u_x * scale_factor
        deformed_y = struct_y + u_y * scale_factor
        deformed_scatter.set_offsets(np.c_[deformed_x[::scatter_step], deformed_y[::scatter_step]])

        # Update quiver (sparse arrows)
        quiver.set_UVC(u_x[::arrow_step] * scale_factor, u_y[::arrow_step] * scale_factor)

        # Update displacement profile along deck
        # Get deck y-coordinates and corresponding displacements
        deck_x_coords = []
        deck_disp_y = []
        for x in range(sim.gap_start_x, sim.gap_end_x):
            y = sim._find_deck_surface(bridge, x)
            if y is not None:
                deck_x_coords.append(x)
                deck_disp_y.append(disp_y[y, x])

        disp_line.set_data(deck_x_coords, deck_disp_y)
        ax2.relim()
        ax2.autoscale_view()

        # Update load position line
        load_marker2.set_xdata([load_x, load_x])

        # Get capacity at this position
        capacity_at_pos = capacity_profile.get(load_x, capacity_profile.get(
            min(capacity_profile.keys(), key=lambda k: abs(k - load_x)), 0))

        # Calculate max displacement
        max_disp = np.max(np.abs(disp_y[struct_y, struct_x]))

        # Update metrics text
        text = '\n'.join([
            f"Load Position: x={load_x}",
            f"",
            f"Applied Load: {load_magnitude:.4f}",
            f"Capacity at position: {capacity_at_pos:.4f}",
            f"",
            f"Max |displacement|: {max_disp:.2e}",
            f"Max stress: {sim.solver.get_max_stress():.4f}",
            f"",
            f"Scale factor: {scale_factor:.1f}x",
            f"Frame: {frame + 1}/{len(load_positions)}",
        ])
        metrics_text.set_text(text)

        return load_marker1, load_marker3, deformed_scatter, quiver, disp_line, metrics_text

    # Create animation
    anim = FuncAnimation(fig, update, init_func=init, frames=len(load_positions),
                         interval=200, blit=False)

    # Save as GIF
    writer = PillowWriter(fps=5)
    anim.save(filename, writer=writer)
    plt.close(fig)

    return anim


def main():
    print("=" * 60)
    print("BRIDGE SIMULATION VISUALIZATION DEMO")
    print("=" * 60)

    # Setup simulation
    print("\nSetting up simulation (100x50 grid)...")
    nx, ny = 100, 50
    sim = BridgeSimulation(
        nx, ny,
        youngs_modulus=1.0,
        yield_strength=1.0,  # Matches MATERIAL_A yield for fair comparison
        density=0.001,  # Low density so self-weight doesn't dominate
        include_self_weight=True
    )

    print(f"  Gap: x={sim.gap_start_x} to x={sim.gap_end_x} (width={sim.gap_end_x - sim.gap_start_x})")
    print(f"  Platform height: {sim.platform_height}")
    print(f"  Deck level: {sim.deck_level}")
    print(f"  Ground level: {sim.ground_level}")

    # Create test bridge designs
    print("\nCreating bridge designs...")
    flat_beam = create_flat_beam(sim, thickness=3)
    filled_arch = create_filled_arch(sim, arch_height=8, thickness=2)
    beam_with_pier = create_beam_with_pier(sim)  # Uses default t=3, w=4
    hanging = create_hanging_structure(sim, deck_thickness=2, hang_depth=4)
    mixed_material = create_mixed_material_bridge(sim, beam_thickness=3)

    # ============================================================
    # Generate visualizations
    # ============================================================

    print("\nGenerating visualizations...")

    # 1. Flat Beam
    print("  1/9: Flat beam analysis")
    fig, metrics = plot_bridge_stress(sim, flat_beam, "Flat Beam Bridge")
    fig.savefig(os.path.join(OUTPUT_DIR, '1_flat_beam.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"       Rating: {metrics['max_load']:.4f}, Cost Eff: {metrics['cost_efficiency']:.6f}")

    # 2. Filled Arch
    print("  2/9: Filled arch analysis")
    fig, metrics = plot_bridge_stress(sim, filled_arch, "Filled Arch Bridge")
    fig.savefig(os.path.join(OUTPUT_DIR, '2_filled_arch.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"       Rating: {metrics['max_load']:.4f}, Cost Eff: {metrics['cost_efficiency']:.6f}")

    # 3. Beam with Pier
    print("  3/9: Beam with pier analysis")
    fig, metrics = plot_bridge_stress(sim, beam_with_pier, "Beam with Center Pier")
    fig.savefig(os.path.join(OUTPUT_DIR, '3_beam_with_pier.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"       Rating: {metrics['max_load']:.4f}, Cost Eff: {metrics['cost_efficiency']:.6f}")

    # 4. Hanging Structure
    print("  4/9: Hanging structure analysis")
    fig, metrics = plot_bridge_stress(sim, hanging, "Hanging Truss Structure")
    fig.savefig(os.path.join(OUTPUT_DIR, '4_hanging_structure.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"       Rating: {metrics['max_load']:.4f}, Cost Eff: {metrics['cost_efficiency']:.6f}")

    # 5. Mixed Material
    print("  5/9: Mixed material analysis")
    fig, metrics = plot_bridge_stress(sim, mixed_material, "Mixed Material Bridge (A+B)")
    fig.savefig(os.path.join(OUTPUT_DIR, '5_mixed_material.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"       Rating: {metrics['max_load']:.4f}, Cost Eff: {metrics['cost_efficiency']:.6f}")
    print(f"       Material A: {metrics['material_A_count']}, Material B: {metrics['material_B_count']}")

    # 6. Comparison
    print("  6/9: Design comparison")
    designs = [
        ("Flat Beam", flat_beam),
        ("Arch", filled_arch),
        ("With Pier", beam_with_pier),
        ("Hanging", hanging),
        ("Mixed Mat.", mixed_material),
    ]
    fig, results = plot_comparison(sim, designs, "Bridge Design Comparison")
    fig.savefig(os.path.join(OUTPUT_DIR, '6_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 7. Traveling load animation (stress)
    print("  7/9: Traveling load animation - stress (flat beam)")
    anim_file = os.path.join(OUTPUT_DIR, '7_traveling_load_animation.gif')
    create_traveling_load_animation(sim, flat_beam, anim_file, step=2)
    print(f"       Animation saved to: {anim_file}")

    # 8. Deformation animation
    print("  8/9: Deformation animation (flat beam)")
    deform_anim_file = os.path.join(OUTPUT_DIR, '8_deformation_animation.gif')
    create_deformation_animation(sim, flat_beam, deform_anim_file, step=2)
    print(f"       Animation saved to: {deform_anim_file}")

    # 9. BridgeOptimizer constraint validation
    print("  9/9: BridgeOptimizer constraint validation")

    # Create optimizer with budget constraint
    # Budget = 150 cost units (Material A costs 1, Material B costs 3)
    optimizer = BridgeOptimizer(
        nx, ny,
        max_budget=150,
        gap_start_x=sim.gap_start_x,
        gap_end_x=sim.gap_end_x,
        platform_height=sim.platform_height
    )

    # Create test cases for constraint validation
    test_cases = []

    # Valid flat beam (within budget)
    test_cases.append(("Valid flat beam", flat_beam, "Should pass"))

    # Disconnected bridge (not connected to both platforms)
    disconnected = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    disconnected[sim.deck_level:sim.deck_level+3, sim.gap_start_x:sim.gap_start_x+10] = 1
    # Leave gap - not connected to right platform
    test_cases.append(("Disconnected (invalid)", disconnected, "Not connected"))

    # Over budget design (too much material)
    over_budget = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    # Fill a large area with expensive Material B
    over_budget[sim.deck_level:sim.deck_level+8, sim.gap_start_x:sim.gap_end_x] = 2
    test_cases.append(("Over budget (invalid)", over_budget, "Exceeds 150 cost"))

    # Mixed material within budget
    mixed_budget = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    gap_width = sim.gap_end_x - sim.gap_start_x
    for x in range(sim.gap_start_x, sim.gap_end_x):
        x_rel = (x - sim.gap_start_x) / gap_width
        if 0.4 <= x_rel <= 0.6:
            mixed_budget[sim.deck_level:sim.deck_level+2, x] = 2  # Material B in center
        else:
            mixed_budget[sim.deck_level:sim.deck_level+2, x] = 1  # Material A elsewhere
    test_cases.append(("Mixed within budget", mixed_budget, "Should pass"))

    # Empty design
    empty = np.zeros((sim.grid_height, sim.grid_width), dtype=int)
    test_cases.append(("Empty design (invalid)", empty, "No material"))

    # Create validation report
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (name, bridge_design, expected) in enumerate(test_cases):
        if i >= len(axes):
            break
        ax = axes[i]

        # Create visualization
        vis = np.zeros((sim.grid_height, sim.grid_width, 3))
        vis[:, :] = [0.95, 0.95, 0.95]
        vis[:sim.platform_height, :sim.gap_start_x] = [0.5, 0.5, 0.5]
        vis[:sim.platform_height, sim.gap_end_x:] = [0.5, 0.5, 0.5]
        vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]
        vis[bridge_design == 1] = [0.2, 0.4, 0.8]  # Material A
        vis[bridge_design == 2] = [0.8, 0.2, 0.2]  # Material B

        ax.imshow(vis, origin='lower', aspect='equal')
        valid, message = optimizer.validate_bridge(bridge_design)
        status = "VALID" if valid else "INVALID"
        color = 'green' if valid else 'red'

        # Calculate cost for display
        cost_A = np.sum(bridge_design == 1) * sim.MATERIAL_A['cost']
        cost_B = np.sum(bridge_design == 2) * sim.MATERIAL_B['cost']
        total_cost = cost_A + cost_B

        ax.set_title(f'{name}\n{status}: {message}\nCost: {total_cost:.0f}/150',
                     fontsize=10, color=color)
        ax.axhline(y=sim.deck_level, color='green', linestyle='--', alpha=0.3)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    # Hide unused axes
    for i in range(len(test_cases), len(axes)):
        axes[i].axis('off')

    fig.suptitle('BridgeOptimizer Constraint Validation (Budget=150)', fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '9_constraint_validation.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Summary
    # ============================================================

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"\n{'Design':<15} {'Rating':>10} {'Cost':>10} {'Cost Eff':>12}")
    print("-" * 50)
    for name, max_load, metrics in results:
        print(f"{name:<15} {max_load:>10.4f} {metrics['total_cost']:>10.1f} {metrics['cost_efficiency']:>12.6f}")

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    print(f"\nAll visualizations saved to:\n  {OUTPUT_DIR}/")
    print()
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith('.png') or f.endswith('.gif'):
            print(f"  - {f}")


if __name__ == "__main__":
    main()
