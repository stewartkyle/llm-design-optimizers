"""
Simulated Annealing Visualization Demo

Demonstrates the simulated annealing optimizer with both representation modes:
- Unrestricted (pixel): Direct grid manipulation baseline
- Restricted (parametric): Domain-specific encodings (lines for bridge, NACA for wing)

Usage:
    cd v3
    source venv/bin/activate
    python demos/simulated_annealing/demo_visualizations.py

Output:
    All figures saved to demos/simulated_annealing/output/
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

from optimizers import SimulatedAnnealing
from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer

# Output directory (relative to this script)
OUTPUT_DIR = os.path.join(script_dir, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_sa_evolution(history, title="SA Evolution"):
    """Plot SA-specific metrics: fitness, temperature, and acceptance over iterations."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    iterations = [h['generation'] for h in history]
    best_fitness = [h['best_fitness'] for h in history]
    current_fitness = [h['current_fitness'] for h in history]
    temperature = [h['temperature'] for h in history]
    accepted = [h['accepted'] for h in history]

    # Fitness plot
    ax = axes[0]
    ax.plot(iterations, best_fitness, 'b-', linewidth=2, label='Best')
    ax.plot(iterations, current_fitness, 'g-', linewidth=1, alpha=0.5, label='Current')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Fitness')
    ax.set_title('Fitness Over Iterations')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Temperature plot
    ax = axes[1]
    ax.plot(iterations, temperature, 'r-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Temperature')
    ax.set_title('Cooling Schedule')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Acceptance rate (rolling window)
    ax = axes[2]
    window = max(1, len(accepted) // 10)
    if len(accepted) > window:
        rolling_rate = []
        for i in range(len(accepted)):
            start = max(0, i - window + 1)
            rolling_rate.append(sum(accepted[start:i+1]) / (i - start + 1))
        ax.plot(iterations, rolling_rate, 'm-', linewidth=2)
    else:
        cum_rate = np.cumsum(accepted) / (np.arange(len(accepted)) + 1)
        ax.plot(iterations, cum_rate, 'm-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Acceptance Rate')
    ax.set_title(f'Acceptance Rate (window={window})')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def plot_bridge_solution(sim, solution, metrics, title="Bridge Solution"):
    """Visualize a bridge solution with stress analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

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
    vis[:, :] = [0.95, 0.95, 0.95]
    vis[:sim.platform_height, :sim.gap_start_x] = [0.4, 0.4, 0.4]
    vis[:sim.platform_height, sim.gap_end_x:] = [0.4, 0.4, 0.4]
    vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]
    vis[solution == 1] = [0.2, 0.4, 0.8]
    vis[solution == 2] = [0.8, 0.2, 0.2]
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


def plot_mode_comparison(results_pixel, results_param, title="Mode Comparison"):
    """Compare unrestricted vs restricted mode performance."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Fitness evolution comparison
    ax = axes[0]
    iter_pixel = [h['generation'] for h in results_pixel['history']]
    fit_pixel = [h['best_fitness'] for h in results_pixel['history']]
    iter_param = [h['generation'] for h in results_param['history']]
    fit_param = [h['best_fitness'] for h in results_param['history']]

    ax.plot(iter_pixel, fit_pixel, 'r-', linewidth=2, label='Pixel (Unrestricted)')
    ax.plot(iter_param, fit_param, 'b-', linewidth=2, label='Parametric (Restricted)')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Best Fitness')
    ax.set_title('Fitness Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Temperature comparison
    ax = axes[1]
    temp_pixel = [h['temperature'] for h in results_pixel['history']]
    temp_param = [h['temperature'] for h in results_param['history']]

    ax.plot(iter_pixel, temp_pixel, 'r-', linewidth=2, label='Pixel')
    ax.plot(iter_param, temp_param, 'b-', linewidth=2, label='Parametric')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Temperature')
    ax.set_title('Cooling Schedules')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Final metrics as text table (avoids mixing incompatible scales)
    ax = axes[2]
    ax.axis('off')

    def _accept_rate(history):
        n = sum(1 for h in history if h['accepted'])
        return 100 * n / len(history) if history else 0

    pixel_t0 = results_pixel['history'][0]['temperature']
    param_t0 = results_param['history'][0]['temperature']
    pixel_time = results_pixel['history'][-1]['time_elapsed']
    param_time = results_param['history'][-1]['time_elapsed']
    pixel_accept = _accept_rate(results_pixel['history'])
    param_accept = _accept_rate(results_param['history'])

    text = '\n'.join([
        f"{'Metric':<18} {'Pixel':>10} {'Parametric':>10}",
        f"{'-'*40}",
        f"{'Final Fitness':<18} {results_pixel['fitness']:>10.4f} {results_param['fitness']:>10.4f}",
        f"{'Initial T':<18} {pixel_t0:>10.4f} {param_t0:>10.4f}",
        f"{'Accept Rate':<18} {pixel_accept:>9.1f}% {param_accept:>9.1f}%",
        f"{'Time (s)':<18} {pixel_time:>10.2f} {param_time:>10.2f}",
    ])
    ax.text(0.05, 0.7, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')
    ax.set_title('Final Results')

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def run_sa_experiment(sa, evaluator, max_iterations, name):
    """Run SA and return results dictionary."""
    print(f"    Running {name}...")
    solution, fitness = sa.optimize(evaluator, max_iterations)
    history = sa.get_history()

    n_accepted = sum(1 for h in history if h['accepted'])
    acceptance_rate = n_accepted / len(history) if history else 0

    print(f"    Final fitness: {fitness:.4f}")
    print(f"    Initial temperature: {sa.initial_temperature:.4f}")
    print(f"    Final temperature: {history[-1]['temperature']:.6f}")
    print(f"    Acceptance rate: {acceptance_rate:.1%}")
    return {
        'solution': solution,
        'fitness': fitness,
        'history': history,
        'name': name
    }


def main():
    print("=" * 60)
    print("SIMULATED ANNEALING VISUALIZATION DEMO")
    print("=" * 60)

    # Use smaller grid for faster demo
    nx, ny = 64, 32
    max_iterations = 200

    print(f"\nConfiguration:")
    print(f"  Grid size: {nx}x{ny}")
    print(f"  Max iterations: {max_iterations}")

    # ============================================================
    # Part 1: Bridge Optimization
    # ============================================================

    print("\n" + "-" * 60)
    print("PART 1: BRIDGE OPTIMIZATION")
    print("-" * 60)

    bridge_opt = BridgeOptimizer(nx, ny, max_material_fraction=0.4)
    bridge_sim = bridge_opt.simulation

    print(f"\nBridge geometry:")
    print(f"  Gap: x={bridge_sim.gap_start_x} to x={bridge_sim.gap_end_x}")
    print(f"  Deck level: y={bridge_sim.deck_level}")

    # 1. Run parametric mode
    print("\n  1/5: Running bridge SA (parametric mode)...")
    sa_bridge_param = SimulatedAnnealing(
        simulation_type='bridge',
        grid_shape=(ny, nx),
        representation='parametric',
        cooling_rate=0.97,
        max_lines=8,
        random_seed=123
    )
    results_bridge_param = run_sa_experiment(
        sa_bridge_param, bridge_opt.evaluate, max_iterations,
        "Bridge Parametric"
    )

    fitness = bridge_opt.evaluate(results_bridge_param['solution'])
    metrics_bridge_param = bridge_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_bridge_solution(bridge_sim, results_bridge_param['solution'],
                                metrics_bridge_param,
                                title=f"Bridge (Parametric) - Fitness: {results_bridge_param['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '1_bridge_parametric_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 2. Run pixel mode
    print("\n  2/5: Running bridge SA (pixel mode)...")
    sa_bridge_pixel = SimulatedAnnealing(
        simulation_type='bridge',
        grid_shape=(ny, nx),
        representation='pixel',
        cooling_rate=0.97,
        random_seed=123
    )
    results_bridge_pixel = run_sa_experiment(
        sa_bridge_pixel, bridge_opt.evaluate, max_iterations,
        "Bridge Pixel"
    )

    fitness = bridge_opt.evaluate(results_bridge_pixel['solution'])
    metrics_bridge_pixel = bridge_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_bridge_solution(bridge_sim, results_bridge_pixel['solution'],
                                metrics_bridge_pixel,
                                title=f"Bridge (Pixel) - Fitness: {results_bridge_pixel['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '2_bridge_pixel_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. SA evolution for parametric
    print("\n  3/5: Generating bridge SA evolution plot...")
    fig = plot_sa_evolution(results_bridge_param['history'],
                              title="Bridge SA - Parametric Mode Evolution")
    fig.savefig(os.path.join(OUTPUT_DIR, '3_bridge_sa_evolution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 4. SA evolution for pixel
    print("\n  4/5: Generating bridge SA pixel evolution plot...")
    fig = plot_sa_evolution(results_bridge_pixel['history'],
                              title="Bridge SA - Pixel Mode Evolution")
    fig.savefig(os.path.join(OUTPUT_DIR, '4_bridge_pixel_evolution.png'),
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

    # Fewer iterations for wing (fluid sim is slow)
    wing_iterations = 30

    print(f"\nWing configuration (reduced for speed - fluid sim is slow):")
    print(f"  Max iterations: {wing_iterations}")
    print(f"  Note: Each iteration = 1 fluid sim evaluation")

    wing_opt = WingOptimizer(nx, ny, max_material_fraction=0.3,
                              reynolds_number=50, inlet_velocity=0.04)
    wing_opt.simulation.max_iterations = 2000

    # 6. Run parametric mode
    print("\n  6/9: Running wing SA (parametric mode)...")
    sa_wing_param = SimulatedAnnealing(
        simulation_type='wing',
        grid_shape=(ny, nx),
        representation='parametric',
        cooling_rate=0.95,
        random_seed=456
    )
    results_wing_param = run_sa_experiment(
        sa_wing_param, wing_opt.evaluate, wing_iterations,
        "Wing Parametric"
    )

    fitness = wing_opt.evaluate(results_wing_param['solution'])
    metrics_wing_param = wing_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_wing_solution(wing_opt, results_wing_param['solution'],
                              metrics_wing_param,
                              title=f"Wing (Parametric) - L/D: {results_wing_param['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '6_wing_parametric_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 7. Run pixel mode
    print("\n  7/9: Running wing SA (pixel mode - brief)...")
    sa_wing_pixel = SimulatedAnnealing(
        simulation_type='wing',
        grid_shape=(ny, nx),
        representation='pixel',
        cooling_rate=0.95,
        random_seed=456
    )
    results_wing_pixel = run_sa_experiment(
        sa_wing_pixel, wing_opt.evaluate, wing_iterations,
        "Wing Pixel"
    )

    fitness = wing_opt.evaluate(results_wing_pixel['solution'])
    metrics_wing_pixel = wing_opt.get_metrics() if np.isfinite(fitness) else None

    fig = plot_wing_solution(wing_opt, results_wing_pixel['solution'],
                              metrics_wing_pixel,
                              title=f"Wing (Pixel) - L/D: {results_wing_pixel['fitness']:.4f}")
    fig.savefig(os.path.join(OUTPUT_DIR, '7_wing_pixel_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 8. SA evolution for parametric
    print("\n  8/9: Generating wing SA evolution plot...")
    fig = plot_sa_evolution(results_wing_param['history'],
                              title="Wing SA - Parametric Mode Evolution")
    fig.savefig(os.path.join(OUTPUT_DIR, '8_wing_sa_evolution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 9. Mode comparison
    print("\n  9/9: Generating wing mode comparison...")
    fig = plot_mode_comparison(results_wing_pixel, results_wing_param,
                                title="Wing: Pixel vs Parametric Mode")
    fig.savefig(os.path.join(OUTPUT_DIR, '9_wing_mode_comparison.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Summary
    # ============================================================

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    print("\nBridge Optimization:")
    print(f"  {'Mode':<15} {'Fitness':>10} {'Accept %':>10} {'Time (s)':>10}")
    print("-" * 47)
    for results in [results_bridge_pixel, results_bridge_param]:
        mode = "Pixel" if "Pixel" in results['name'] else "Parametric"
        n_accepted = sum(1 for h in results['history'] if h['accepted'])
        accept_pct = 100 * n_accepted / len(results['history'])
        time_s = results['history'][-1]['time_elapsed']
        print(f"  {mode:<15} {results['fitness']:>10.4f} {accept_pct:>9.1f}% {time_s:>10.2f}")

    print("\nWing Optimization:")
    print(f"  {'Mode':<15} {'Fitness':>10} {'Accept %':>10} {'Time (s)':>10}")
    print("-" * 47)
    for results in [results_wing_pixel, results_wing_param]:
        mode = "Pixel" if "Pixel" in results['name'] else "Parametric"
        n_accepted = sum(1 for h in results['history'] if h['accepted'])
        accept_pct = 100 * n_accepted / len(results['history'])
        time_s = results['history'][-1]['time_elapsed']
        print(f"  {mode:<15} {results['fitness']:>10.4f} {accept_pct:>9.1f}% {time_s:>10.2f}")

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
