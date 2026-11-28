"""
Visualization utilities for simulations.
Common plotting functions for flow fields, forces, and optimization progress.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Optional, List, Tuple, Any


def plot_flow_field(ux: np.ndarray, uy: np.ndarray, obstacle: np.ndarray,
                   title: str = "Flow Field", figsize: Tuple[int, int] = (10, 6)) -> Any:
    """
    Plot velocity field with streamlines and obstacle.

    Args:
        ux: x-component of velocity
        uy: y-component of velocity
        obstacle: Boolean mask of obstacle positions
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Velocity magnitude
    velocity_mag = np.sqrt(ux**2 + uy**2)
    im = ax1.imshow(velocity_mag, cmap='viridis', origin='lower', aspect='equal')
    ax1.contour(obstacle, levels=[0.5], colors='white', linewidths=2)
    ax1.set_title('Velocity Magnitude')
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    plt.colorbar(im, ax=ax1)

    # Streamlines
    ny, nx = ux.shape
    Y, X = np.mgrid[0:ny:min(ny//20, 10), 0:nx:min(nx//40, 10)]
    stride_y = max(1, ny // 20)
    stride_x = max(1, nx // 40)
    ax2.streamplot(X, Y, ux[::stride_y, ::stride_x], uy[::stride_y, ::stride_x],
                  density=1.5, color='blue', linewidth=1)
    ax2.contourf(obstacle, levels=[0.5, 1], colors='gray', alpha=0.8)
    ax2.set_title('Streamlines')
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_aspect('equal')

    fig.suptitle(title)
    plt.tight_layout()

    return fig


def plot_force_history(force_history: List[Tuple[float, float]],
                      title: str = "Force Convergence") -> Any:
    """
    Plot convergence history of forces.

    Args:
        force_history: List of (drag, lift) force tuples
        title: Plot title

    Returns:
        Matplotlib figure
    """
    if not force_history:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    iterations = np.arange(len(force_history))
    drag_forces = [f[0] for f in force_history]
    lift_forces = [f[1] for f in force_history]

    # Force evolution
    ax1.plot(iterations, drag_forces, 'b-', label='Drag', alpha=0.7)
    ax1.plot(iterations, lift_forces, 'r-', label='Lift', alpha=0.7)
    ax1.set_xlabel('Iteration (×100)')
    ax1.set_ylabel('Force')
    ax1.set_title('Force Evolution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Lift/Drag ratio
    if any(d != 0 for d in drag_forces):
        ld_ratio = [l/d if d != 0 else 0 for l, d in zip(lift_forces, drag_forces)]
        ax2.plot(iterations, ld_ratio, 'g-', alpha=0.7)
        ax2.set_xlabel('Iteration (×100)')
        ax2.set_ylabel('Lift/Drag Ratio')
        ax2.set_title('L/D Ratio Evolution')
        ax2.grid(True, alpha=0.3)

    fig.suptitle(title)
    plt.tight_layout()

    return fig


def plot_optimization_progress(fitness_history: List[float],
                             best_solutions: Optional[List[np.ndarray]] = None,
                             title: str = "Optimization Progress") -> Any:
    """
    Plot optimization progress over iterations.

    Args:
        fitness_history: List of fitness values
        best_solutions: Optional list of best solutions found
        title: Plot title

    Returns:
        Matplotlib figure
    """
    if not fitness_history:
        return None

    # Mask the -inf "no valid design found yet" sentinel to NaN so it neither
    # collapses the y-axis nor breaks argmax; matplotlib draws a gap for it.
    fh = np.array([f if np.isfinite(f) else np.nan for f in fitness_history],
                  dtype=float)
    has_valid = bool(np.any(np.isfinite(fh)))

    if best_solutions is None:
        # Single plot for fitness only
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        ax.plot(fh, 'b-', linewidth=2)
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Fitness')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # Mark best fitness (over valid generations only)
        if has_valid:
            best_idx = int(np.nanargmax(fh))
            ax.plot(best_idx, fh[best_idx], 'r*', markersize=15,
                   label=f'Best: {fh[best_idx]:.3f}')
            ax.legend()

    else:
        # Multiple plots including solution evolution
        n_solutions = min(len(best_solutions), 6)
        fig = plt.figure(figsize=(15, 8))

        # Fitness plot
        ax1 = plt.subplot(2, 1, 1)
        ax1.plot(fh, 'b-', linewidth=2)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Fitness')
        ax1.set_title('Fitness Evolution')
        ax1.grid(True, alpha=0.3)

        # Solution snapshots
        for i in range(n_solutions):
            ax = plt.subplot(2, n_solutions, n_solutions + i + 1)
            idx = i * (len(best_solutions) - 1) // (n_solutions - 1) if n_solutions > 1 else 0
            ax.imshow(best_solutions[idx], cmap='binary', origin='lower')
            ax.set_title(f'Iter {idx}')
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(title)

    plt.tight_layout()
    return fig


def plot_pressure_field(pressure: np.ndarray, obstacle: np.ndarray,
                       title: str = "Pressure Field") -> Any:
    """
    Plot pressure field around obstacle.

    Args:
        pressure: Pressure field
        obstacle: Boolean mask of obstacle
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Normalize pressure for better visualization
    p_min, p_max = np.percentile(pressure[~obstacle], [1, 99])
    im = ax.imshow(pressure, cmap='coolwarm', origin='lower', aspect='equal',
                  vmin=p_min, vmax=p_max)
    ax.contour(obstacle, levels=[0.5], colors='black', linewidths=2)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.colorbar(im, ax=ax, label='Pressure')

    plt.tight_layout()
    return fig


def plot_vorticity(ux: np.ndarray, uy: np.ndarray, obstacle: np.ndarray,
                  title: str = "Vorticity") -> Any:
    """
    Plot vorticity field.

    Args:
        ux: x-component of velocity
        uy: y-component of velocity
        obstacle: Boolean mask of obstacle
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Calculate vorticity: ω = ∂v/∂x - ∂u/∂y
    vorticity = np.gradient(uy, axis=1) - np.gradient(ux, axis=0)

    # Symmetric colormap limits
    vort_max = np.percentile(np.abs(vorticity[~obstacle]), 99)
    im = ax.imshow(vorticity, cmap='RdBu_r', origin='lower', aspect='equal',
                  vmin=-vort_max, vmax=vort_max)
    ax.contour(obstacle, levels=[0.5], colors='black', linewidths=2)
    ax.set_title(title)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.colorbar(im, ax=ax, label='Vorticity')

    plt.tight_layout()
    return fig


def create_animation(simulation_states: List[dict], interval: int = 100) -> Any:
    """
    Create animation from simulation states.

    Args:
        simulation_states: List of simulation state dictionaries
        interval: Time between frames in milliseconds

    Returns:
        Animation object
    """
    if not simulation_states:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    def update(frame):
        state = simulation_states[frame]

        for ax in axes.flat:
            ax.clear()

        # Velocity magnitude
        ax = axes[0, 0]
        velocity_mag = np.sqrt(state['ux']**2 + state['uy']**2)
        ax.imshow(velocity_mag, cmap='viridis', origin='lower', aspect='equal')
        ax.contour(state['obstacle'], levels=[0.5], colors='white', linewidths=2)
        ax.set_title(f'Velocity (t={frame})')

        # Vorticity
        ax = axes[0, 1]
        vorticity = np.gradient(state['uy'], axis=1) - np.gradient(state['ux'], axis=0)
        vort_max = np.percentile(np.abs(vorticity), 99)
        ax.imshow(vorticity, cmap='RdBu_r', origin='lower', aspect='equal',
                 vmin=-vort_max, vmax=vort_max)
        ax.contour(state['obstacle'], levels=[0.5], colors='black', linewidths=2)
        ax.set_title('Vorticity')

        # Pressure
        ax = axes[1, 0]
        if 'pressure' in state:
            ax.imshow(state['pressure'], cmap='coolwarm', origin='lower', aspect='equal')
            ax.contour(state['obstacle'], levels=[0.5], colors='black', linewidths=2)
        ax.set_title('Pressure')

        # Forces
        ax = axes[1, 1]
        if 'force_history' in state and state['force_history']:
            iterations = np.arange(len(state['force_history']))
            drag = [f[0] for f in state['force_history']]
            lift = [f[1] for f in state['force_history']]
            ax.plot(iterations, drag, 'b-', label='Drag', alpha=0.7)
            ax.plot(iterations, lift, 'r-', label='Lift', alpha=0.7)
            ax.legend()
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Force')
        ax.set_title('Forces')

        plt.tight_layout()

    anim = FuncAnimation(fig, update, frames=len(simulation_states),
                        interval=interval, blit=False)

    return anim


def plot_comparison(solutions: List[Tuple[str, np.ndarray, dict]],
                   title: str = "Solution Comparison") -> Any:
    """
    Compare multiple solutions side by side.

    Args:
        solutions: List of (name, wing_design, metrics) tuples
        title: Plot title

    Returns:
        Matplotlib figure
    """
    n_solutions = len(solutions)
    if n_solutions == 0:
        return None

    fig, axes = plt.subplots(2, n_solutions, figsize=(5*n_solutions, 10))

    if n_solutions == 1:
        axes = axes.reshape(-1, 1)

    for i, (name, design, metrics) in enumerate(solutions):
        # Wing design
        ax = axes[0, i]
        ax.imshow(design, cmap='binary', origin='lower', aspect='equal')
        ax.set_title(name)
        ax.set_xlabel('x')
        ax.set_ylabel('y')

        # Metrics bar chart
        ax = axes[1, i]
        if metrics:
            metric_names = ['Lift', 'Drag', 'L/D']
            metric_values = [
                metrics.get('lift_force', 0),
                metrics.get('drag_force', 0),
                metrics.get('lift_to_drag_ratio', 0)
            ]
            colors = ['green', 'red', 'blue']
            bars = ax.bar(metric_names, metric_values, color=colors, alpha=0.7)
            ax.set_ylabel('Value')
            ax.set_title('Performance Metrics')

            # Add value labels
            for bar, val in zip(bars, metric_values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.3f}', ha='center', va='bottom')

    fig.suptitle(title)
    plt.tight_layout()

    return fig