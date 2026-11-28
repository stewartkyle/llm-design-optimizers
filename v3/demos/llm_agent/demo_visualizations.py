"""
LLM Agent Visualization Demo

Demonstrates the LLM agent optimizer on both simulation types:
- Bridge: Maximize load capacity using coordinate-based shapes
- Wing: Maximize the lift-to-drag ratio using row-string pixel grids

Uses claude-sonnet-4-6 with a 2-second inter-call delay (Tier 1 rate limits).

Usage:
    cd v3
    source venv/bin/activate
    python demos/llm_agent/demo_visualizations.py

Output:
    All results and figures saved to demos/llm_agent/output/
"""

import sys
import os
import json
import time

# Add src/main to path for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(script_dir))
sys.path.insert(0, os.path.join(project_root, 'src', 'main'))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless operation
import matplotlib.pyplot as plt

from optimizers import LLMAgent
from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer

# Output directory (relative to this script)
OUTPUT_DIR = os.path.join(script_dir, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configuration
GRID_WIDTH = 64
GRID_HEIGHT = 32
MODEL = 'claude-sonnet-4-6'
BRIDGE_ITERATIONS = 3
WING_ITERATIONS = 3
INTER_CALL_DELAY = 2  # seconds between API calls


class RateLimitedLLMAgent(LLMAgent):
    """LLM Agent subclass that adds a delay between API calls and logs responses."""

    def __init__(self, *args, log_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._call_count = 0
        self._log_path = log_path or os.path.join(OUTPUT_DIR, 'api_responses.jsonl')
        # Clear previous log
        with open(self._log_path, 'w') as f:
            pass

    def _call_api(self, messages):
        print(f"    Calling API (waiting {INTER_CALL_DELAY}s for rate limit)...")
        time.sleep(INTER_CALL_DELAY)
        text, usage = super()._call_api(messages)
        self._call_count += 1
        # Log the raw response
        entry = {
            'call_number': self._call_count,
            'response_text': text,
            'usage': usage,
        }
        with open(self._log_path, 'a') as f:
            f.write(json.dumps(entry) + '\n')
        return text, usage


# ================================================================== #
# Visualization functions
# ================================================================== #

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


def plot_wing_solution(wing_opt, solution, metrics, title="Wing Solution"):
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
            ux, uy = wing_opt.simulation.get_velocity_field()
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


def plot_llm_evolution(history, title="LLM Agent Evolution"):
    """Plot LLM agent optimization progress: fitness and token usage."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    iterations = [h['generation'] for h in history]
    best_fitness = [h['best_fitness'] for h in history]
    current_fitness = [h['current_fitness'] if h['current_fitness'] is not None else -1.0
                       for h in history]
    input_tokens = [h['input_tokens'] for h in history]
    output_tokens = [h['output_tokens'] for h in history]

    # Fitness plot
    ax = axes[0]
    ax.plot(iterations, best_fitness, 'b-o', linewidth=2, markersize=8, label='Best')
    ax.plot(iterations, current_fitness, 'g--s', linewidth=1, markersize=6,
            alpha=0.7, label='Current')
    for i, h in enumerate(history):
        if not h['parse_success']:
            ax.axvline(x=h['generation'], color='red', linestyle=':', alpha=0.5)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Fitness')
    ax.set_title('Fitness Over Iterations')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Token usage plot
    ax = axes[1]
    width = 0.35
    x = np.arange(len(iterations))
    ax.bar(x - width/2, input_tokens, width, label='Input', color='steelblue', alpha=0.8)
    ax.bar(x + width/2, output_tokens, width, label='Output', color='coral', alpha=0.8)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Tokens')
    ax.set_title('Token Usage Per Iteration')
    ax.set_xticks(x)
    ax.set_xticklabels(iterations)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()
    return fig


def print_iteration_results(agent):
    """Print per-iteration results for an LLM agent run."""
    for entry in agent.history:
        status = "OK" if entry['parse_success'] else "PARSE FAIL"
        current = entry['current_fitness']
        current_str = f"{current:.4f}" if current is not None else "N/A"
        print(
            f"    Iteration {entry['generation']}: "
            f"fitness={current_str}, best={entry['best_fitness']:.4f}, "
            f"tokens={entry['input_tokens']}in/{entry['output_tokens']}out "
            f"[{status}]"
        )
    print(f"    Total tokens: {agent._total_input_tokens} input, "
          f"{agent._total_output_tokens} output")


# ================================================================== #
# Main
# ================================================================== #

def main():
    print("=" * 60)
    print("LLM AGENT VISUALIZATION DEMO")
    print("=" * 60)

    print(f"\nConfiguration:")
    print(f"  Grid size: {GRID_WIDTH}x{GRID_HEIGHT}")
    print(f"  Model: {MODEL}")

    # ============================================================
    # Part 1: Bridge Optimization
    # ============================================================

    print("\n" + "-" * 60)
    print("PART 1: BRIDGE OPTIMIZATION")
    print("-" * 60)

    bridge_opt = BridgeOptimizer(
        grid_width=GRID_WIDTH,
        grid_height=GRID_HEIGHT,
        max_material_fraction=0.5,
    )
    bridge_sim = bridge_opt.simulation

    print(f"\nBridge geometry:")
    print(f"  Gap: x={bridge_sim.gap_start_x} to x={bridge_sim.gap_end_x}")
    print(f"  Platform height: {bridge_sim.platform_height}")
    print(f"  Deck level: y={bridge_sim.deck_level}")
    print(f"  Material budget: {bridge_opt.max_budget:.1f}")
    print(f"  Iterations: {BRIDGE_ITERATIONS}")

    # Create bridge agent
    bridge_agent = RateLimitedLLMAgent(
        simulation_type='bridge',
        grid_shape=(GRID_HEIGHT, GRID_WIDTH),
        model=MODEL,
        simulation_config={
            'gap_start': bridge_opt.gap_start_x,
            'gap_end': bridge_opt.gap_end_x,
            'platform_height': bridge_sim.platform_height,
            'deck_level': bridge_sim.deck_level,
            'max_budget': bridge_opt.max_budget,
        },
        metrics_fn=bridge_opt.get_metrics,
        log_path=os.path.join(OUTPUT_DIR, 'bridge_api_responses.jsonl'),
    )

    # 1. Run bridge optimization
    print(f"\n  1/6: Running bridge LLM agent optimization...")
    bridge_solution, bridge_fitness = bridge_agent.optimize(
        evaluator=bridge_opt.evaluate,
        max_generations=BRIDGE_ITERATIONS,
    )
    print_iteration_results(bridge_agent)

    # Re-evaluate best solution to populate simulation state for visualization
    fitness = bridge_opt.evaluate(bridge_solution)
    bridge_metrics = bridge_opt.get_metrics() if np.isfinite(fitness) else None

    # 2. Bridge solution visualization
    print(f"\n  2/6: Generating bridge solution visualization...")
    fig = plot_bridge_solution(
        bridge_sim, bridge_solution, bridge_metrics,
        title=f"LLM Agent Bridge - Fitness: {bridge_fitness:.4f}"
    )
    fig.savefig(os.path.join(OUTPUT_DIR, '1_bridge_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 3. Bridge evolution plot
    print(f"  3/6: Generating bridge evolution plot...")
    fig = plot_llm_evolution(
        bridge_agent.history,
        title="LLM Agent - Bridge Optimization Evolution"
    )
    fig.savefig(os.path.join(OUTPUT_DIR, '2_bridge_llm_evolution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Part 2: Wing Optimization
    # ============================================================

    print("\n" + "-" * 60)
    print("PART 2: WING OPTIMIZATION")
    print("-" * 60)

    wing_opt = WingOptimizer(
        GRID_WIDTH, GRID_HEIGHT,
        max_material_fraction=0.3,
        reynolds_number=50,
        inlet_velocity=0.04,
        max_iterations=2000,
    )

    print(f"\nWing configuration (reduced LBM iterations for speed):")
    print(f"  Max material pixels: {wing_opt.max_material_pixels}")
    print(f"  Reynolds number: 50")
    print(f"  LBM max iterations: {wing_opt.simulation.max_iterations}")
    print(f"  Iterations: {WING_ITERATIONS}")
    print(f"  Note: Each iteration = 1 fluid sim evaluation (slow)")

    # Create wing agent
    wing_agent = RateLimitedLLMAgent(
        simulation_type='wing',
        grid_shape=(GRID_HEIGHT, GRID_WIDTH),
        model=MODEL,
        simulation_config={
            'max_material_pixels': wing_opt.max_material_pixels,
            'boundary_buffer': 2,
            'reynolds_number': 50,
        },
        metrics_fn=wing_opt.get_metrics,
        log_path=os.path.join(OUTPUT_DIR, 'wing_api_responses.jsonl'),
    )

    # 4. Run wing optimization
    print(f"\n  4/6: Running wing LLM agent optimization...")
    wing_solution, wing_fitness = wing_agent.optimize(
        evaluator=wing_opt.evaluate,
        max_generations=WING_ITERATIONS,
    )
    print_iteration_results(wing_agent)

    # Re-evaluate best solution for visualization
    fitness = wing_opt.evaluate(wing_solution)
    wing_metrics = wing_opt.get_metrics() if np.isfinite(fitness) else None

    # 5. Wing solution visualization
    print(f"\n  5/6: Generating wing solution visualization...")
    fig = plot_wing_solution(
        wing_opt, wing_solution, wing_metrics,
        title=f"LLM Agent Wing - L/D: {wing_fitness:.4f}"
    )
    fig.savefig(os.path.join(OUTPUT_DIR, '3_wing_solution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # 6. Wing evolution plot
    print(f"  6/6: Generating wing evolution plot...")
    fig = plot_llm_evolution(
        wing_agent.history,
        title="LLM Agent - Wing Optimization Evolution"
    )
    fig.savefig(os.path.join(OUTPUT_DIR, '4_wing_llm_evolution.png'),
                dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ============================================================
    # Save data outputs
    # ============================================================

    np.save(os.path.join(OUTPUT_DIR, 'bridge_best_design.npy'), bridge_solution)
    np.save(os.path.join(OUTPUT_DIR, 'wing_best_design.npy'), wing_solution)

    with open(os.path.join(OUTPUT_DIR, 'bridge_history.json'), 'w') as f:
        json.dump(bridge_agent.history, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, 'wing_history.json'), 'w') as f:
        json.dump(wing_agent.history, f, indent=2)

    # ============================================================
    # Summary
    # ============================================================

    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    print("\nBridge Optimization:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-' * 32}")
    print(f"  {'Best Fitness':<20} {bridge_fitness:>10.4f}")
    print(f"  {'Input Tokens':<20} {bridge_agent._total_input_tokens:>10}")
    print(f"  {'Output Tokens':<20} {bridge_agent._total_output_tokens:>10}")
    print(f"  {'Parse Successes':<20} {sum(1 for h in bridge_agent.history if h['parse_success']):>10}")
    print(f"  {'Time (s)':<20} {bridge_agent.history[-1]['time_elapsed']:>10.1f}")

    print("\nWing Optimization:")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-' * 32}")
    print(f"  {'Best Fitness':<20} {wing_fitness:>10.4f}")
    print(f"  {'Input Tokens':<20} {wing_agent._total_input_tokens:>10}")
    print(f"  {'Output Tokens':<20} {wing_agent._total_output_tokens:>10}")
    print(f"  {'Parse Successes':<20} {sum(1 for h in wing_agent.history if h['parse_success']):>10}")
    print(f"  {'Time (s)':<20} {wing_agent.history[-1]['time_elapsed']:>10.1f}")

    print("\n" + "=" * 60)
    print("COMPLETE")
    print("=" * 60)
    print(f"\nAll outputs saved to:\n  {OUTPUT_DIR}/")
    print()
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if f.endswith(('.png', '.npy', '.json', '.jsonl')):
            print(f"  - {f}")


if __name__ == '__main__':
    main()
