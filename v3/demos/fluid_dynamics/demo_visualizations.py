"""
Fluid Dynamics Visualization Demo

Demonstrates all visualization capabilities for the LBM fluid simulation.
Generates sample flow fields, force histories, and comparison plots.

Usage:
    cd v3
    source venv/bin/activate
    python demos/fluid_dynamics/demo_visualizations.py

Output:
    All figures saved to demos/fluid_dynamics/output/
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

from simulations import FluidDynamicsSimulation
from simulations.visualization import (
    plot_flow_field,
    plot_force_history,
    plot_optimization_progress,
    plot_pressure_field,
    plot_vorticity,
    plot_comparison,
    create_animation
)
from simulations.wing_optimizer import WingOptimizer
from optimizers import GeneticAlgorithm
from matplotlib.animation import PillowWriter

# Output directory (relative to this script)
OUTPUT_DIR = os.path.join(script_dir, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def create_airfoil(nx, ny, chord=40, thickness=6, camber=3, angle_deg=5, x_start=None, y_center=None):
    """Create a cambered airfoil shape with angle of attack.

    Args:
        angle_deg: Angle of attack in degrees. Positive tilts leading edge up.
    """
    if x_start is None:
        x_start = nx // 4
    if y_center is None:
        y_center = ny // 2

    obstacle = np.zeros((ny, nx), dtype=int)
    angle_rad = np.radians(angle_deg)

    for i in range(chord):
        x = x_start + i
        # NACA-like thickness distribution (simplified)
        t = thickness * (1 - (2*i/chord - 1)**2)
        # Camber line
        c = camber * np.sin(np.pi * i / chord)
        # Angle of attack: leading edge up means y decreases as i increases
        aoa_offset = (chord - i) * np.tan(angle_rad)

        y_top = int(y_center + c + aoa_offset + t/2)
        y_bot = int(y_center + c + aoa_offset - t/2)

        for y in range(max(0, y_bot), min(ny, y_top + 1)):
            obstacle[y, x] = 1
    return obstacle


def create_tilted_plate(nx, ny, chord=35, angle_deg=10):
    """Create a tilted flat plate."""
    obstacle = np.zeros((ny, nx), dtype=int)
    angle_rad = np.radians(angle_deg)
    cx, cy = nx // 4, ny // 2
    for i in range(chord):
        x = cx + i
        y_offset = -int(i * np.tan(angle_rad))
        y = cy + y_offset
        if 0 <= x < nx and 2 <= y < ny - 2:
            obstacle[y-1:y+2, x] = 1
    return obstacle


def main():
    print("=" * 60)
    print("FLUID DYNAMICS VISUALIZATION DEMO")
    print("=" * 60)

    # Setup simulation
    print("\nSetting up simulation (128x64 grid, Re=100)...")
    nx, ny = 128, 64
    sim = FluidDynamicsSimulation(
        nx, ny,
        reynolds_number=100,
        inlet_velocity=0.05,
        max_iterations=5000
    )

    # Create test shapes
    airfoil = create_airfoil(nx, ny)
    tilted_plate = create_tilted_plate(nx, ny, angle_deg=12)

    # Run simulation on airfoil
    print("Running simulation on airfoil shape...")
    sim.evaluate(airfoil)
    airfoil_metrics = sim.get_detailed_metrics()

    # Capture flow field data
    ux, uy = sim.get_velocity_field()
    pressure = sim.get_pressure_field()
    obstacle = sim.solver.obstacle.copy()
    force_history = sim.force_history.copy()

    print(f"  Lift: {airfoil_metrics['lift_force']:.4f}")
    print(f"  Drag: {airfoil_metrics['drag_force']:.4f}")
    print(f"  L/D:  {airfoil_metrics['lift_to_drag_ratio']:.3f}")
    print(f"  Converged: {airfoil_metrics['converged']}")

    # ============================================================
    # Generate all visualizations
    # ============================================================

    print("\nGenerating visualizations...")

    # 1. Flow Field
    print("  1/8: Flow field (velocity + streamlines)")
    fig = plot_flow_field(ux, uy, obstacle, title="Flow Around Airfoil")
    fig.savefig(os.path.join(OUTPUT_DIR, '1_flow_field.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2. Force History
    print("  2/8: Force convergence history")
    fig = plot_force_history(force_history, title="Force Convergence History")
    fig.savefig(os.path.join(OUTPUT_DIR, '2_force_history.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. Pressure Field
    print("  3/8: Pressure distribution")
    fig = plot_pressure_field(pressure, obstacle, title="Pressure Distribution")
    fig.savefig(os.path.join(OUTPUT_DIR, '3_pressure_field.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 4. Vorticity Field
    print("  4/8: Vorticity field")
    fig = plot_vorticity(ux, uy, obstacle, title="Vorticity Field")
    fig.savefig(os.path.join(OUTPUT_DIR, '4_vorticity.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 5. Optimization Progress (real GA run)
    print("  5/8: Optimization progress (GA parametric wing optimization)")
    ga = GeneticAlgorithm(
        simulation_type='wing',
        grid_shape=(ny, nx),
        representation='parametric',
        population_size=10,
        mutation_rate=0.1,
        random_seed=42
    )
    wing_opt = WingOptimizer(nx, ny, max_material_fraction=0.3,
                             reynolds_number=100, inlet_velocity=0.05,
                             max_iterations=2000)
    n_gen = 5
    print(f"       Running GA ({n_gen} generations, population 10, 2000 LBM iters)...")
    _, best_fitness = ga.optimize(
        evaluator=wing_opt.evaluate,
        max_generations=n_gen
    )
    history = ga.get_history()
    fitness_history = [rec['best_fitness'] for rec in history]
    print(f"       Best fitness: {best_fitness:.4f}")
    fig = plot_optimization_progress(fitness_history, title="GA Wing Optimization Progress")
    fig.savefig(os.path.join(OUTPUT_DIR, '5_optimization_progress.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 6. Solution Comparison
    print("  6/8: Wing design comparison")

    # Run additional simulations for comparison
    sim.evaluate(tilted_plate)
    plate_metrics = sim.get_detailed_metrics()

    rectangle = np.zeros((ny, nx), dtype=int)
    rectangle[ny//2-4:ny//2+4, nx//4:nx//4+25] = 1
    sim.evaluate(rectangle)
    rect_metrics = sim.get_detailed_metrics()

    solutions = [
        ("Airfoil", airfoil, airfoil_metrics),
        ("Tilted Plate 12°", tilted_plate, plate_metrics),
        ("Rectangle", rectangle, rect_metrics)
    ]
    fig = plot_comparison(solutions, title="Wing Design Comparison")
    fig.savefig(os.path.join(OUTPUT_DIR, '6_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 7. Flow Animation
    print("  7/8: Flow evolution animation")
    # Collect simulation states from the start to show flow development
    sim_anim = FluidDynamicsSimulation(
        nx, ny,
        reynolds_number=100,
        inlet_velocity=0.05,
        max_iterations=5000
    )
    sim_anim.solver.set_obstacle(airfoil)

    # Capture states from the beginning to show flow evolution
    print("       Capturing animation frames (200 frames, 50 steps each)...")
    simulation_states = []
    force_history_anim = []
    steps_per_frame = 50
    n_frames = 200

    # Capture initial state (t=0)
    simulation_states.append({
        'ux': sim_anim.solver.ux.copy(),
        'uy': sim_anim.solver.uy.copy(),
        'pressure': sim_anim.solver.rho.copy() / 3.0,
        'obstacle': sim_anim.solver.obstacle.copy(),
        'force_history': []
    })

    for _ in range(n_frames - 1):
        # Run steps between frames
        for step in range(steps_per_frame):
            sim_anim.solver.step()
            # Sample forces every 10 steps
            if step % 10 == 0:
                drag, lift = sim_anim.solver.calculate_forces()
                force_history_anim.append((drag, lift))

        # Capture state
        simulation_states.append({
            'ux': sim_anim.solver.ux.copy(),
            'uy': sim_anim.solver.uy.copy(),
            'pressure': sim_anim.solver.rho.copy() / 3.0,
            'obstacle': sim_anim.solver.obstacle.copy(),
            'force_history': force_history_anim.copy()
        })

    if simulation_states:
        anim = create_animation(simulation_states, interval=200)
        if anim is not None:
            anim_file = os.path.join(OUTPUT_DIR, '7_flow_animation.gif')
            writer = PillowWriter(fps=5)
            anim.save(anim_file, writer=writer)
            plt.close()
            print(f"       Animation saved to: {anim_file}")
        else:
            print("       Warning: Could not create animation")
    else:
        print("       Warning: No simulation states captured")

    # 8. WingOptimizer Constraint Validation
    print("  8/8: WingOptimizer constraint validation")
    # max_material_fraction=0.1 means max budget is ~820 pixels (128*64*0.1)
    optimizer = WingOptimizer(nx, ny, max_material_fraction=0.1)

    # Create test cases for constraint validation
    test_cases = []

    # Valid airfoil
    test_cases.append(("Valid airfoil", airfoil))

    # Disconnected wing (two separate pieces)
    disconnected = np.zeros((ny, nx), dtype=int)
    disconnected[ny//2-2:ny//2+2, nx//4:nx//4+10] = 1
    disconnected[ny//2-2:ny//2+2, nx//4+20:nx//4+30] = 1  # Gap in middle
    test_cases.append(("Disconnected (invalid)", disconnected))

    # Wing exceeding budget
    over_budget = np.zeros((ny, nx), dtype=int)
    over_budget[ny//4:3*ny//4, nx//5:4*nx//5] = 1  # Large solid block
    test_cases.append(("Over budget (invalid)", over_budget))

    # Wing in boundary buffer (within 2 pixels of edge)
    in_buffer = np.zeros((ny, nx), dtype=int)
    in_buffer[1:5, nx//4:nx//4+20] = 1  # Too close to bottom edge
    test_cases.append(("In boundary buffer (invalid)", in_buffer))

    # Empty wing
    empty = np.zeros((ny, nx), dtype=int)
    test_cases.append(("Empty design (invalid)", empty))

    # Create validation report
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (name, wing) in enumerate(test_cases):
        if i >= len(axes):
            break
        ax = axes[i]
        ax.imshow(wing, cmap='binary', origin='lower', aspect='equal')
        valid, message = optimizer.validate_wing(wing)
        status = "VALID" if valid else "INVALID"
        color = 'green' if valid else 'red'
        ax.set_title(f'{name}\n{status}: {message}', fontsize=10, color=color)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

        # Show design space bounds
        ax.axhline(y=2, color='orange', linestyle='--', alpha=0.5, linewidth=1)
        ax.axhline(y=ny-3, color='orange', linestyle='--', alpha=0.5, linewidth=1)
        ax.axvline(x=2, color='orange', linestyle='--', alpha=0.5, linewidth=1)
        ax.axvline(x=nx-3, color='orange', linestyle='--', alpha=0.5, linewidth=1)

    # Hide unused axes
    for i in range(len(test_cases), len(axes)):
        axes[i].axis('off')

    fig.suptitle('WingOptimizer Constraint Validation\n(Orange dashed = boundary buffer)', fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, '8_constraint_validation.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Summary
    # ============================================================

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
