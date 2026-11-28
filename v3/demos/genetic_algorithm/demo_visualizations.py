"""
Genetic Algorithm Visualization Demo

Demonstrates the genetic algorithm optimizer with both representation modes:
- Unrestricted (pixel): Direct grid manipulation baseline
- Restricted (parametric): Domain-specific encodings (lines for bridge, NACA for wing)

Usage:
    cd v3
    source venv/bin/activate
    python demos/genetic_algorithm/demo_visualizations.py

Output:
    All figures saved to demos/genetic_algorithm/output/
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

from optimizers import GeneticAlgorithm
from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer

# Output directory (relative to this script)
OUTPUT_DIR = os.path.join(script_dir, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_fitness_evolution(history, title="Fitness Evolution"):
    """Plot fitness over generations."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    generations = [h['generation'] for h in history]
    best_fitness = [h['best_fitness'] for h in history]
    mean_fitness = [h['mean_fitness'] for h in history]
    mean_valid = [h['mean_valid_fitness'] for h in history]
    valid_count = [h['valid_count'] for h in history]

    # Fitness plot
    ax = axes[0]
    ax.plot(generations, best_fitness, 'b-', linewidth=2, label='Best')
    ax.plot(generations, mean_valid, 'g--', linewidth=1, label='Mean (valid only)')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Fitness')
    ax.set_title('Fitness Over Generations')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Valid count plot
    ax = axes[1]
    ax.plot(generations, valid_count, 'r-', linewidth=2)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Valid Individuals')
    ax.set_title('Population Validity')
    ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_bridge_solution(sim, solution, metrics, title="Bridge Solution"):
    """Visualize a bridge solution with stress analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Handle case where metrics might be None or incomplete
    if metrics is None:
        metrics = {}
    max_load = metrics.get('max_load', 0)
    max_stress = metrics.get('max_stress', 0)
    connected = metrics.get('connected', False)
    material_A = metrics.get('material_A_count', np.sum(solution == 1))
    material_B = metrics.get('material_B_count', np.sum(solution == 2))
    total_cost = metrics.get('total_cost', material_A + 3 * material_B)
    efficiency = metrics.get('efficiency', 0)
    cost_efficiency = metrics.get('cost_efficiency', 0)

    # Structure visualization
    ax = axes[0]
    vis = np.zeros((sim.grid_height, sim.grid_width, 3))
    vis[:, :] = [0.95, 0.95, 0.95]  # Background
    vis[:sim.platform_height, :sim.gap_start_x] = [0.4, 0.4, 0.4]  # Left platform
    vis[:sim.platform_height, sim.gap_end_x:] = [0.4, 0.4, 0.4]   # Right platform
    vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]     # Ground
    vis[solution == 1] = [0.2, 0.4, 0.8]  # Material A
    vis[solution == 2] = [0.8, 0.2, 0.2]  # Material B
    ax.imshow(vis, origin='lower', aspect='equal')
    ax.axhline(y=sim.deck_level, color='green', linestyle='--', alpha=0.3)
    ax.set_title('Bridge Structure')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Stress field (if valid)
    ax = axes[1]
    if max_load > 0:
        stress = sim.solver.get_stress_field()
        masked_stress = np.ma.masked_where(solution == 0, stress)
        im = ax.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal')
        plt.colorbar(im, ax=ax)
        ax.set_title(f'Stress Field (max={max_stress:.4f})')
    else:
        ax.imshow(vis, origin='lower', aspect='equal')
        ax.text(0.5, 0.5, 'Invalid Design\n(not connected or failed)', ha='center', va='center',
                transform=ax.transAxes, fontsize=12, color='red',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.set_title('Stress Field (N/A)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Metrics
    ax = axes[2]
    ax.axis('off')
    text = '\n'.join([
        f"Max Load (Rating): {max_load:.4f}",
        f"Max Stress: {max_stress:.4f}",
        f"Connected: {'Yes' if connected else 'No'}",
        f"",
        f"Material A: {material_A} pixels",
        f"Material B: {material_B} pixels",
        f"Total Cost: {total_cost:.1f}",
        f"",
        f"Efficiency: {efficiency:.6f}",
        f"Cost Efficiency: {cost_efficiency:.6f}",
    ])
    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    ax.set_title('Metrics')

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_wing_solution(sim, solution, metrics, title="Wing Solution"):
    """Visualize a wing solution with flow field."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Handle case where metrics might be None or incomplete
    if metrics is None:
        metrics = {}
    lift = metrics.get('lift_force', 0)
    drag = metrics.get('drag_force', 0)
    ld_ratio = metrics.get('lift_to_drag_ratio', 0)
    converged = metrics.get('converged', False)
    iterations = metrics.get('iterations', 0)
    pixels = metrics.get('obstacle_pixels', np.sum(solution > 0))

    # Wing shape
    ax = axes[0]
    ax.imshow(solution, cmap='binary', origin='lower', aspect='equal')
    ax.set_title('Wing Shape')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Velocity field (if valid)
    ax = axes[1]
    if lift != 0 or drag != 0:
        try:
            ux, uy = sim.simulation.get_velocity_field()
            velocity_mag = np.sqrt(ux**2 + uy**2)
            im = ax.imshow(velocity_mag, cmap='viridis', origin='lower', aspect='equal')
            ax.contour(solution, levels=[0.5], colors='white', linewidths=1)
            plt.colorbar(im, ax=ax)
            ax.set_title('Velocity Magnitude')
        except Exception:
            ax.imshow(solution, cmap='binary', origin='lower', aspect='equal')
            ax.set_title('Velocity Field (N/A)')
    else:
        ax.imshow(solution, cmap='binary', origin='lower', aspect='equal')
        ax.text(0.5, 0.5, 'Invalid Design\n(disconnected or failed)', ha='center', va='center',
                transform=ax.transAxes, fontsize=12, color='red',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax.set_title('Velocity Field (N/A)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Metrics
    ax = axes[2]
    ax.axis('off')
    text = '\n'.join([
        f"Lift Force: {lift:.4f}",
        f"Drag Force: {drag:.4f}",
        f"Lift/Drag Ratio: {ld_ratio:.3f}",
        f"",
        f"Converged: {'Yes' if converged else 'No'}",
        f"Iterations: {iterations}",
        f"",
        f"Obstacle Pixels: {pixels}",
    ])
    ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    ax.set_title('Metrics')

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_rasterization_examples(ga, n_examples=6, title="Rasterization Examples"):
    """Show how parametric representations are rasterized to pixels."""
    fig, axes = plt.subplots(2, n_examples, figsize=(3*n_examples, 6))

    for i in range(n_examples):
        # Generate random individual
        if ga.simulation_type == 'bridge':
            individual = ga._random_bridge_lines()
            # Show line parameters
            ax = axes[0, i]
            ax.axis('off')
            text = f"Lines: {len(individual)}\n"
            for j, line in enumerate(individual[:3]):  # Show first 3 lines
                text += f"L{j+1}: ({line['x1']:.2f},{line['y1']:.2f})->\n"
                text += f"    ({line['x2']:.2f},{line['y2']:.2f})\n"
                text += f"    t={line['thickness']}, m={line['material']}\n"
            if len(individual) > 3:
                text += f"... +{len(individual)-3} more"
            ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=8,
                    verticalalignment='top', fontfamily='monospace')
            ax.set_title(f'Params #{i+1}')
        else:  # wing
            individual = ga._random_naca_params()
            ax = axes[0, i]
            ax.axis('off')
            text = '\n'.join([
                f"camber: {individual['max_camber']:.3f}",
                f"cam_pos: {individual['camber_position']:.2f}",
                f"thick: {individual['max_thickness']:.3f}",
                f"chord: {individual['chord_fraction']:.2f}",
                f"y_pos: {individual['center_y']:.2f}",
                f"AoA: {individual['angle_of_attack']:.1f} deg",
            ])
            ax.text(0.1, 0.9, text, transform=ax.transAxes, fontsize=8,
                    verticalalignment='top', fontfamily='monospace')
            ax.set_title(f'Params #{i+1}')

        # Rasterize and show
        pixels = ga._individual_to_pixels(individual)
        ax = axes[1, i]
        if ga.simulation_type == 'bridge':
            vis = np.zeros((*pixels.shape, 3))
            vis[:, :] = [0.95, 0.95, 0.95]
            vis[pixels == 1] = [0.2, 0.4, 0.8]
            vis[pixels == 2] = [0.8, 0.2, 0.2]
            ax.imshow(vis, origin='lower', aspect='equal')
        else:
            ax.imshow(pixels, cmap='binary', origin='lower', aspect='equal')
        ax.set_title(f'Rasterized #{i+1}')
        ax.set_xlabel('x')
        if i == 0:
            ax.set_ylabel('y')

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_mode_comparison(results_pixel, results_param, title="Mode Comparison"):
    """Compare unrestricted vs restricted mode performance."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Fitness evolution comparison
    ax = axes[0]
    gen_pixel = [h['generation'] for h in results_pixel['history']]
    fit_pixel = [h['best_fitness'] for h in results_pixel['history']]
    gen_param = [h['generation'] for h in results_param['history']]
    fit_param = [h['best_fitness'] for h in results_param['history']]

    ax.plot(gen_pixel, fit_pixel, 'r-', linewidth=2, label='Pixel (Unrestricted)')
    ax.plot(gen_param, fit_param, 'b-', linewidth=2, label='Parametric (Restricted)')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best Fitness')
    ax.set_title('Fitness Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Valid individuals comparison
    ax = axes[1]
    valid_pixel = [h['valid_count'] for h in results_pixel['history']]
    valid_param = [h['valid_count'] for h in results_param['history']]

    ax.plot(gen_pixel, valid_pixel, 'r-', linewidth=2, label='Pixel')
    ax.plot(gen_param, valid_param, 'b-', linewidth=2, label='Parametric')
    ax.set_xlabel('Generation')
    ax.set_ylabel('Valid Individuals')
    ax.set_title('Population Validity')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Final metrics comparison
    ax = axes[2]
    metrics = ['Final Fitness', 'Valid Count\n(final)', 'Time (s)']
    pixel_vals = [
        results_pixel['fitness'],
        results_pixel['history'][-1]['valid_count'],
        results_pixel['history'][-1]['time_elapsed']
    ]
    param_vals = [
        results_param['fitness'],
        results_param['history'][-1]['valid_count'],
        results_param['history'][-1]['time_elapsed']
    ]

    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width/2, pixel_vals, width, label='Pixel', color='red', alpha=0.7)
    ax.bar(x + width/2, param_vals, width, label='Parametric', color='blue', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel('Value')
    ax.set_title('Final Results')
    ax.legend()

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def run_ga_experiment(ga, evaluator, max_generations, name):
    """Run GA and return results dictionary."""
    print(f"    Running {name}...")
    solution, fitness = ga.optimize(evaluator, max_generations)
    history = ga.get_history()
    print(f"    Final fitness: {fitness:.4f}")
    print(f"    Valid in final gen: {history[-1]['valid_count']}/{ga.population_size}")
    return {
        'solution': solution,
        'fitness': fitness,
        'history': history,
        'name': name
    }


def main():
    print("=" * 60)
    print("GENETIC ALGORITHM VISUALIZATION DEMO")
    print("=" * 60)

    # Use smaller grid for faster demo
    nx, ny = 64, 32
    population_size = 30
    max_generations = 20

    print(f"\nConfiguration:")
    print(f"  Grid size: {nx}x{ny}")
    print(f"  Population: {population_size}")
    print(f"  Generations: {max_generations}")

    # ============================================================
    # Part 1: Bridge Optimization
    # ============================================================

    print("\n" + "-" * 60)
    print("PART 1: BRIDGE OPTIMIZATION")
    print("-" * 60)

    # Setup bridge optimizer (contains its own BridgeSimulation internally)
    bridge_opt = BridgeOptimizer(nx, ny, max_material_fraction=0.4)
    bridge_sim = bridge_opt.simulation

    print(f"\nBridge geometry:")
    print(f"  Gap: x={bridge_sim.gap_start_x} to x={bridge_sim.gap_end_x}")
    print(f"  Deck level: y={bridge_sim.deck_level}")

    # 1. Show rasterization examples for bridge
    print("\n  1/5: Generating bridge rasterization examples...")
    ga_bridge_raster = GeneticAlgorithm(
        simulation_type='bridge',
        grid_shape=(ny, nx),
        representation='parametric',
        max_lines=8,
        random_seed=42
    )
    fig = plot_rasterization_examples(ga_bridge_raster, n_examples=6,
                                       title="Bridge: Line Segment Rasterization")
    fig.savefig(os.path.join(OUTPUT_DIR, '1_bridge_rasterization.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2. Run parametric mode
    print("\n  2/5: Running bridge GA (parametric mode)...")
    ga_bridge_param = GeneticAlgorithm(
        simulation_type='bridge',
        grid_shape=(ny, nx),
        representation='parametric',
        population_size=population_size,
        max_lines=8,
        random_seed=123
    )
    results_bridge_param = run_ga_experiment(
        ga_bridge_param, bridge_opt.evaluate, max_generations,
        "Bridge Parametric"
    )

    # Evaluate final solution for visualization
    fitness = bridge_opt.evaluate(results_bridge_param['solution'])
    metrics_bridge_param = bridge_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_bridge_solution(bridge_sim, results_bridge_param['solution'],
                                metrics_bridge_param,
                                title=f"Bridge (Parametric) - Fitness: {results_bridge_param['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '2_bridge_parametric_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. Run pixel mode
    print("\n  3/5: Running bridge GA (pixel mode)...")
    ga_bridge_pixel = GeneticAlgorithm(
        simulation_type='bridge',
        grid_shape=(ny, nx),
        representation='pixel',
        population_size=population_size,
        random_seed=123
    )
    results_bridge_pixel = run_ga_experiment(
        ga_bridge_pixel, bridge_opt.evaluate, max_generations,
        "Bridge Pixel"
    )

    fitness = bridge_opt.evaluate(results_bridge_pixel['solution'])
    metrics_bridge_pixel = bridge_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_bridge_solution(bridge_sim, results_bridge_pixel['solution'],
                                metrics_bridge_pixel,
                                title=f"Bridge (Pixel) - Fitness: {results_bridge_pixel['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '3_bridge_pixel_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 4. Fitness evolution for parametric
    print("\n  4/5: Generating bridge fitness evolution plot...")
    fig = plot_fitness_evolution(results_bridge_param['history'],
                                  title="Bridge GA - Parametric Mode Evolution")
    fig.savefig(os.path.join(OUTPUT_DIR, '4_bridge_fitness_evolution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 5. Mode comparison
    print("\n  5/5: Generating bridge mode comparison...")
    fig = plot_mode_comparison(results_bridge_pixel, results_bridge_param,
                                title="Bridge: Pixel vs Parametric Mode")
    fig.savefig(os.path.join(OUTPUT_DIR, '5_bridge_mode_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Part 2: Wing Optimization
    # ============================================================

    print("\n" + "-" * 60)
    print("PART 2: WING OPTIMIZATION")
    print("-" * 60)

    # Use much smaller parameters for wing (fluid sim is very slow)
    # Each evaluation takes ~10 seconds, so keep total evaluations low
    wing_generations = 3
    wing_pop_size = 8

    print(f"\nWing configuration (minimal for speed - fluid sim is slow):")
    print(f"  Population: {wing_pop_size}")
    print(f"  Generations: {wing_generations}")
    print(f"  Note: ~{wing_pop_size * (wing_generations + 1)} fluid sim evaluations expected")

    # Setup wing simulation with reduced iterations for faster demo
    wing_opt = WingOptimizer(nx, ny, max_material_fraction=0.3,
                              reynolds_number=50, inlet_velocity=0.04)
    # Reduce max iterations for faster evaluation (less accurate but faster)
    wing_opt.simulation.max_iterations = 2000

    # 6. Show rasterization examples for wing
    print("\n  6/10: Generating wing rasterization examples...")
    ga_wing_raster = GeneticAlgorithm(
        simulation_type='wing',
        grid_shape=(ny, nx),
        representation='parametric',
        random_seed=42
    )
    fig = plot_rasterization_examples(ga_wing_raster, n_examples=6,
                                       title="Wing: NACA Airfoil Rasterization")
    fig.savefig(os.path.join(OUTPUT_DIR, '6_wing_rasterization.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 7. Run parametric mode
    print("\n  7/10: Running wing GA (parametric mode)...")
    ga_wing_param = GeneticAlgorithm(
        simulation_type='wing',
        grid_shape=(ny, nx),
        representation='parametric',
        population_size=wing_pop_size,
        random_seed=456
    )
    results_wing_param = run_ga_experiment(
        ga_wing_param, wing_opt.evaluate, wing_generations,
        "Wing Parametric"
    )

    fitness = wing_opt.evaluate(results_wing_param['solution'])
    metrics_wing_param = wing_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_wing_solution(wing_opt, results_wing_param['solution'],
                              metrics_wing_param,
                              title=f"Wing (Parametric) - L/D: {results_wing_param['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '7_wing_parametric_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 8. Run pixel mode (very brief - mostly invalid solutions expected)
    print("\n  8/10: Running wing GA (pixel mode - brief)...")
    ga_wing_pixel = GeneticAlgorithm(
        simulation_type='wing',
        grid_shape=(ny, nx),
        representation='pixel',
        population_size=wing_pop_size,
        random_seed=456
    )
    results_wing_pixel = run_ga_experiment(
        ga_wing_pixel, wing_opt.evaluate, wing_generations,
        "Wing Pixel"
    )

    fitness = wing_opt.evaluate(results_wing_pixel['solution'])
    metrics_wing_pixel = wing_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_wing_solution(wing_opt, results_wing_pixel['solution'],
                              metrics_wing_pixel,
                              title=f"Wing (Pixel) - L/D: {results_wing_pixel['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '8_wing_pixel_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 9. Fitness evolution for parametric
    print("\n  9/10: Generating wing fitness evolution plot...")
    fig = plot_fitness_evolution(results_wing_param['history'],
                                  title="Wing GA - Parametric Mode Evolution")
    fig.savefig(os.path.join(OUTPUT_DIR, '9_wing_fitness_evolution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 10. Mode comparison
    print("\n  10/10: Generating wing mode comparison...")
    fig = plot_mode_comparison(results_wing_pixel, results_wing_param,
                                title="Wing: Pixel vs Parametric Mode")
    fig.savefig(os.path.join(OUTPUT_DIR, '10_wing_mode_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Summary
    # ============================================================

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    print("\nBridge Optimization:")
    print(f"  {'Mode':<15} {'Fitness':>10} {'Valid':>8} {'Time (s)':>10}")
    print("-" * 45)
    for results in [results_bridge_pixel, results_bridge_param]:
        mode = "Pixel" if "Pixel" in results['name'] else "Parametric"
        valid = results['history'][-1]['valid_count']
        time_s = results['history'][-1]['time_elapsed']
        print(f"  {mode:<15} {results['fitness']:>10.4f} {valid:>8} {time_s:>10.2f}")

    print("\nWing Optimization:")
    print(f"  {'Mode':<15} {'Fitness':>10} {'Valid':>8} {'Time (s)':>10}")
    print("-" * 45)
    for results in [results_wing_pixel, results_wing_param]:
        mode = "Pixel" if "Pixel" in results['name'] else "Parametric"
        valid = results['history'][-1]['valid_count']
        time_s = results['history'][-1]['time_elapsed']
        print(f"  {mode:<15} {results['fitness']:>10.4f} {valid:>8} {time_s:>10.2f}")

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
