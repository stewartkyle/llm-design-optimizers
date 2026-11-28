"""
Streamlit Web UI for Thesis Optimizer

Provides a browser-based interface for configuring and running optimization
experiments on bridge and wing simulations using GA, SA, or LLM Agent.

Usage:
    cd v3
    streamlit run src/main/ui/app.py
"""

import sys
import os
import io
import csv
import time
import json
import threading
from datetime import datetime
from pathlib import Path

# Path setup (same pattern as demo scripts)
ui_dir = os.path.dirname(os.path.abspath(__file__))
main_dir = os.path.dirname(ui_dir)
v3_dir = os.path.dirname(os.path.dirname(main_dir))
sys.path.insert(0, main_dir)

# Pin BLAS to one thread per process. Without this, parallel GA runs would
# spawn N worker processes each trying to use all cores via OpenBLAS, leading
# to severe oversubscription. setdefault preserves any explicit override the
# user (or a profiling harness) may have set externally.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
from PIL import Image

from simulations.bridge_optimizer import BridgeOptimizer
from optimizers.utils import get_thickness_range
from experiment_factory import (
    create_evaluator,
    create_optimizer,
    make_eval_callable,
    build_run_metadata,
    run_optimization_thread,
    GRID_PRESETS,
    MULTI_OBJECTIVE_SETS,
)
from ui.snapshots import (
    SnapshotManager,
    render_thumbnail,
    list_runs,
    list_snapshots,
    load_final_pareto,
)
from ui.cross_sim import (
    evaluate_bridge,
    run_cross_simulation,
    compute_wind_forces,
    evaluate_wind_stress,
    translate_field_to_bridge_coords,
)


# -- Session state initialization --
def init_session_state():
    defaults = {
        'running': False,
        'stop_event': None,
        'thread_status': None,
        'optimizer': None,
        'evaluator_obj': None,
        'history': [],
        'best_solution': None,
        'best_fitness': -1.0,
        'max_gen': 20,
        'error_msg': None,
        'manual_results': None,
        'snapshot_manager': None,
        'snapshot_interval': 5,
        'run_dir': None,
        'sim_label_active': None,
        'opt_type_active': None,
        'results_finalized': False,
        'cross_sim_results': None,
        'cross_sim_source': None,
        'mode_override': None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_resource(show_spinner=False, max_entries=8)
def _browser_evaluator(sim_type, grid_w, grid_h, sim_params_items):
    """Cached evaluator factory for the run-browser thumbnail path.

    Safe to share across browser-mode reruns because the only consumer
    (render_thumbnail) reads geometry but does not call evaluate(). Do NOT
    reuse this for paths that mutate evaluator state (e.g. "Load best to
    session", which re-evaluates the loaded design).
    """
    return create_evaluator(sim_type, grid_w, grid_h, dict(sim_params_items))

# Per-pair Pareto-chart display metadata:
#   objective_set -> (x-axis label, y-axis label, second axis stored negated?)
# When the second axis is stored negated (maximize-all convention), the chart
# and captions flip its sign back to the raw human-facing value.
PARETO_DISPLAY = {
    'load_cost': ('Load capacity', 'Material cost (lower is better)', True),
    'load_wind': ('Load capacity', 'Wind safety margin', False),
    'lift_drag': ('Lift force', 'Drag force (lower is better)', True),
}

# Short (f1, f2) labels for inline metrics and point captions.
PARETO_SHORT = {
    'load_cost': ('load', 'cost'),
    'load_wind': ('load', 'wind margin'),
    'lift_drag': ('lift', 'drag'),
}


def _pareto_headline_metric(objective_set, front, current_best):
    """(label, value_str) for the headline metric of a Pareto run.

    For the wing lift+drag pair the headline is the best lift-to-drag ratio on
    the front: efficiency is the wing's figure of merit (we rejected raw lift as
    degenerate for the single-objective fitness), it makes the two wing modes
    directly comparable, and unlike "max lift" it is robust to negative-drag
    artifacts (whose L/D is negative and so never the maximum). The bridge pairs
    keep the f1 extreme (max load capacity), which is the bridge's figure of
    merit. `front` is the latest archive as a list of [f1, f2] = [lift, -drag]
    objective vectors.
    """
    if objective_set == 'lift_drag':
        F = np.asarray(front, dtype=float)
        if F.size:
            lift = F[:, 0]
            drag = -F[:, 1]                       # archive stores (lift, -drag)
            usable = np.abs(drag) > 1e-10
            if np.any(usable):
                best_ld = float(np.max(lift[usable] / drag[usable]))
                return "Best L/D (front)", f"{best_ld:.4f}"
        return "Best L/D (front)", "n/a"
    f1_name = PARETO_SHORT[objective_set][0]
    return f"Best {f1_name.capitalize()} (f1)", f"{current_best:.4f}"


def launch_optimization(sim_type, grid_width, grid_height, sim_params,
                        opt_type, opt_params):
    """Create evaluator + optimizer, start background thread."""
    st.session_state.error_msg = None
    st.session_state.best_solution = None
    st.session_state.best_fitness = -1.0
    st.session_state.history = []
    st.session_state.manual_results = None
    st.session_state.results_finalized = False

    evaluator_obj = create_evaluator(sim_type, grid_width, grid_height, sim_params)
    grid_shape = (grid_height, grid_width)
    optimizer = create_optimizer(opt_type, sim_type, grid_shape, opt_params, evaluator_obj)

    objective_set = opt_params.get('objective_set', 'single')
    eval_callable = make_eval_callable(objective_set, evaluator_obj, opt_params)

    st.session_state.evaluator_obj = evaluator_obj
    st.session_state.optimizer = optimizer
    st.session_state.running = True
    st.session_state.sim_label_active = sim_type
    st.session_state.opt_type_active = opt_type
    st.session_state.objective_set = objective_set

    stop_event = threading.Event()
    status = {'finished': False, 'state': 'running', 'error': None}
    st.session_state.stop_event = stop_event
    st.session_state.thread_status = status

    max_gen = opt_params.get('max_generations', 20)
    st.session_state.max_gen = max_gen

    run_dir = Path(v3_dir) / 'runs' / datetime.now().strftime('%Y%m%d_%H%M%S')
    metadata = build_run_metadata(
        sim_type=sim_type, grid_width=grid_width, grid_height=grid_height,
        sim_params=sim_params, opt_type=opt_type, opt_params=opt_params,
        max_generations=max_gen, objective_set=objective_set, optimizer=optimizer)
    st.session_state.run_dir = run_dir
    st.session_state.snapshot_manager = SnapshotManager(
        run_dir, st.session_state.snapshot_interval, metadata)

    n_workers = opt_params.get('n_workers') or 1
    parallel = n_workers > 1
    thread = threading.Thread(
        target=run_optimization_thread,
        args=(optimizer, eval_callable, max_gen, stop_event, status, parallel),
        daemon=True,
    )
    add_script_run_ctx(thread, get_script_run_ctx())
    thread.start()


# -- Visualization functions --
def plot_solution(evaluator_obj, solution, sim_type):
    """Plot a solution with structure, field, and metrics panels."""
    sim = evaluator_obj.simulation
    # Side effect: populates sim.solver / velocity-field state used below.
    evaluator_obj.evaluate(solution)
    metrics = evaluator_obj.get_metrics()

    if sim_type == 'Bridge':
        return _plot_bridge(sim, solution, metrics)
    else:
        return _plot_wing(evaluator_obj, solution, metrics)


def _plot_bridge(sim, solution, metrics):
    """Bridge visualization: structure, stress field, metrics text."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    if metrics is None:
        metrics = {}
    max_load = metrics.get('max_load', 0)
    max_stress = metrics.get('max_stress', 0)
    connected = metrics.get('connected', False)
    material_A = metrics.get('material_A_count', int(np.sum(solution == 1)))
    material_B = metrics.get('material_B_count', int(np.sum(solution == 2)))
    total_cost = metrics.get('total_cost', material_A + 3 * material_B)
    efficiency = metrics.get('efficiency', 0)
    cost_efficiency = metrics.get('cost_efficiency', 0)

    # Structure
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

    # Stress field
    ax = axes[1]
    if max_load > 0:
        stress = sim.solver.get_stress_field()
        masked_stress = np.ma.masked_where(solution == 0, stress)
        im = ax.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal')
        plt.colorbar(im, ax=ax)
        ax.set_title(f'Stress Field (max={max_stress:.4f})')
    else:
        ax.imshow(vis, origin='lower', aspect='equal')
        if metrics.get('valid') is False:
            label = f"Invalid\n({metrics.get('reason', 'validation failed')})"
        elif not connected:
            label = 'Disconnected\n(not joined to both abutments)'
        else:
            label = 'Zero capacity\n(connected but cannot bear load)'
        ax.text(0.5, 0.5, label,
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='red',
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

    fig.suptitle('Bridge Solution')
    plt.tight_layout()
    return fig


def _plot_wing(evaluator_obj, solution, metrics):
    """Wing visualization: shape, velocity field, metrics text."""
    sim = evaluator_obj.simulation
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    if metrics is None:
        metrics = {}
    lift = metrics.get('lift_force', 0)
    drag = metrics.get('drag_force', 0)
    ld_ratio = metrics.get('lift_to_drag_ratio', 0)
    converged = metrics.get('converged', False)
    iterations = metrics.get('iterations', 0)
    pixels = metrics.get('obstacle_pixels', int(np.sum(solution > 0)))

    # Wing shape
    ax = axes[0]
    ax.imshow(solution, cmap='binary', origin='lower', aspect='equal')
    ax.set_title('Wing Shape')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Velocity field
    ax = axes[1]
    if lift != 0 or drag != 0:
        try:
            ux, uy = sim.get_velocity_field()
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
        ax.text(0.5, 0.5, 'Invalid Design\n(disconnected or failed)',
                ha='center', va='center', transform=ax.transAxes,
                fontsize=12, color='red',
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

    fig.suptitle('Wing Solution')
    plt.tight_layout()
    return fig


def plot_fitness_history(history, opt_type):
    """Plot fitness evolution, adapted per optimizer type."""
    if not history:
        return None

    fig, ax = plt.subplots(figsize=(8, 4))
    generations = [h['generation'] for h in history]
    # Mask the -inf "no valid design found yet" sentinel to NaN so matplotlib
    # draws a gap instead of collapsing the y-axis; the curve then starts at the
    # first generation that found a valid design (common for pixel baselines).
    best_fitness = [h['best_fitness'] if np.isfinite(h['best_fitness']) else np.nan
                    for h in history]

    ax.plot(generations, best_fitness, 'b-', linewidth=2, label='Best Fitness')

    if opt_type == 'Genetic Algorithm':
        mean_valid = [h.get('mean_valid_fitness', 0) for h in history]
        ax.plot(generations, mean_valid, 'g--', linewidth=1, label='Mean Valid Fitness')

    elif opt_type == 'Simulated Annealing':
        current = [c if np.isfinite(c) else np.nan
                   for c in (h.get('current_fitness', 0.0) for h in history)]
        ax.plot(generations, current, 'r--', linewidth=1, label='Current Fitness')

    elif opt_type == 'LLM Agent':
        # Plot current fitness, marking parse failures
        for i, h in enumerate(history):
            cf = h.get('current_fitness')
            if cf is not None and np.isfinite(cf):
                color = 'green' if h.get('parse_success', True) else 'red'
                ax.plot(h['generation'], cf, 'o',
                        color=color, markersize=5)
        ax.plot([], [], 'o', color='green', label='Parse Success')
        ax.plot([], [], 'o', color='red', label='Parse Failure')

    ax.set_xlabel('Generation')
    ax.set_ylabel('Fitness')
    ax.set_title('Fitness History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_pareto_2d(history, objective_set):
    """Plot the Pareto front from a multi-objective run.

    Top axis: 2D scatter of all archive points colored by generation, with
    the most recent front overlaid as a connected line.
    Bottom axis: hypervolume vs generation.
    """
    if not history:
        return None

    x_label, y_label, f2_negated = PARETO_DISPLAY[objective_set]
    # Negated axes (e.g. -cost, -drag) are flipped back to their raw value.
    f2_transform = (lambda v: -v) if f2_negated else (lambda v: v)

    fig, axes = plt.subplots(2, 1, figsize=(8, 8), gridspec_kw={'height_ratios': [2, 1]})

    # Top: scatter all archive points across generations, plus latest front line
    last_front = history[-1].get('pareto_front', [])
    cmap = plt.cm.viridis
    n_gen = len(history)
    for i, rec in enumerate(history):
        front = rec.get('pareto_front', [])
        if not front:
            continue
        F = np.array(front)
        color = cmap(i / max(1, n_gen - 1))
        axes[0].scatter(F[:, 0], [f2_transform(v) for v in F[:, 1]],
                        c=[color], s=12, alpha=0.5)

    if last_front:
        F = np.array(last_front)
        order = np.argsort(F[:, 0])
        Fs = F[order]
        axes[0].plot(Fs[:, 0], [f2_transform(v) for v in Fs[:, 1]],
                     'r-o', label=f'Final front ({len(Fs)} pts)', markersize=5)
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel(y_label)
    axes[0].set_title('Pareto Front (color = generation)')
    if last_front:
        axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bottom: hypervolume vs generation
    gens = [h['generation'] for h in history]
    hvs = [h.get('hypervolume_2d', 0.0) for h in history]
    axes[1].plot(gens, hvs, 'b-', linewidth=2)
    axes[1].set_xlabel('Generation')
    axes[1].set_ylabel('Hypervolume (2D)')
    axes[1].set_title('Hypervolume Convergence')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_pareto_2d_plotly(front_objectives, objective_set, history=None):
    """Interactive Plotly scatter of the final Pareto front.

    Trace points are emitted in the same order as `front_objectives` so the
    caller's design list and the chart's `customdata` indices align. Returns
    (figure, front_curve_number) -- the second value lets the click handler
    ignore clicks on the optional history-background trace.
    """
    F = np.asarray(front_objectives, dtype=float)
    if F.size == 0:
        return None, 0

    x_label, y_label, f2_negated = PARETO_DISPLAY[objective_set]
    f2_transform = (lambda v: -v) if f2_negated else (lambda v: v)

    fig = go.Figure()

    # Background: per-generation archive points
    if history:
        bg_x, bg_y, bg_gen = [], [], []
        for i, rec in enumerate(history):
            gen = int(rec.get('generation', i))
            for o in rec.get('pareto_front', []):
                bg_x.append(float(o[0]))
                bg_y.append(f2_transform(float(o[1])))
                bg_gen.append(gen)
        if bg_x:
            fig.add_trace(go.Scatter(
                x=bg_x, y=bg_y,
                mode='markers',
                marker=dict(
                    size=5,
                    color=bg_gen,
                    colorscale='Viridis',
                    opacity=0.5,
                    showscale=True,
                    colorbar=dict(title='Generation', thickness=10, len=0.7),
                ),
                hovertemplate=(f'Gen %{{marker.color}}<br>'
                               f'{x_label}: %{{x:.4f}}<br>'
                               f'{y_label}: %{{y:.4f}}<extra></extra>'),
                name='Archive history',
                showlegend=False,
            ))

    # Foreground: final front (last trace == clickable trace)
    customdata = [[i] for i in range(len(F))]
    fig.add_trace(go.Scatter(
        x=F[:, 0].tolist(),
        y=[f2_transform(float(v)) for v in F[:, 1]],
        mode='markers+lines',
        marker=dict(size=10, color='crimson'),
        line=dict(color='crimson', width=1, dash='dot'),
        customdata=customdata,
        hovertemplate=(f'{x_label}: %{{x:.4f}}<br>'
                       f'{y_label}: %{{y:.4f}}'
                       '<extra>Click to view design</extra>'),
        name='Final front',
        showlegend=False,
    ))

    fig.update_layout(
        xaxis_title=x_label,
        yaxis_title=y_label,
        title=f'Pareto Front ({len(F)} pts)',
        height=420,
        margin=dict(l=50, r=20, t=50, b=50),
        paper_bgcolor='white',
        plot_bgcolor='white',
        font=dict(color='black'),
    )
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)',
                     zeroline=False, linecolor='black')
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='rgba(0,0,0,0.1)',
                     zeroline=False, linecolor='black')
    return fig, len(fig.data) - 1


def plot_hypervolume_history(history):
    """One-axis hypervolume-vs-generation chart for static results views."""
    if not history:
        return None
    fig, ax = plt.subplots(figsize=(8, 3))
    gens = [h['generation'] for h in history]
    hvs = [h.get('hypervolume_2d', 0.0) for h in history]
    ax.plot(gens, hvs, 'b-', linewidth=2)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Hypervolume (2D)')
    ax.set_title('Hypervolume Convergence')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def _selected_pareto_index(event, n_points, front_curve_number=0):
    """Extract the clicked Pareto point's design index from a plotly_chart event.

    Only resolves clicks on the front trace (curve_number == front_curve_number);
    clicks on the background history scatter return None. Tries customdata
    first; falls back to point_index / point_number, which are indices into
    the trace. Callers must keep their design list in the same order the
    front trace was plotted so the fallback resolves correctly.
    """
    if not event:
        return None
    sel = event.get('selection') if isinstance(event, dict) else getattr(event, 'selection', None)
    if not sel:
        return None
    pts = sel.get('points') if isinstance(sel, dict) else getattr(sel, 'points', None)
    if not pts:
        return None
    p0 = pts[0]
    is_dict = isinstance(p0, dict)

    def _get(obj, key):
        return obj.get(key) if is_dict else getattr(obj, key, None)

    # Reject clicks on non-front traces (e.g. the history background scatter).
    cn = _get(p0, 'curve_number')
    if cn is not None:
        try:
            if int(cn) != front_curve_number:
                return None
        except (TypeError, ValueError):
            pass

    # Try customdata (may be [idx], [[idx]], or scalar depending on serialization)
    cd = _get(p0, 'customdata')
    if cd is not None:
        try:
            v = cd
            for _ in range(3):
                if isinstance(v, (int, float)):
                    break
                if hasattr(v, '__len__') and not isinstance(v, (str, bytes)) and len(v) > 0:
                    v = v[0]
                else:
                    break
            idx = int(v)
            if 0 <= idx < n_points:
                return idx
        except (TypeError, ValueError, IndexError):
            pass

    # Fallback: point_index (trace-position index)
    v = _get(p0, 'point_index')
    if v is not None:
        try:
            idx = int(v)
            if 0 <= idx < n_points:
                return idx
        except (TypeError, ValueError):
            pass

    return None


# -- Manual drawing helpers --
def make_background_image(evaluator_obj, sim_type, canvas_width, canvas_height):
    """Create a background image for the drawing canvas."""
    grid_w = evaluator_obj.grid_width
    grid_h = evaluator_obj.grid_height

    img = np.ones((canvas_height, canvas_width, 4), dtype=np.uint8) * 255

    # Scale factors
    sx = canvas_width / grid_w
    sy = canvas_height / grid_h

    if sim_type == 'Bridge':
        sim = evaluator_obj.simulation
        sy_int = max(1, int(sy))
        x_left = int(sim.gap_start_x * sx)
        x_right = int(sim.gap_end_x * sx)
        # Platforms: grid rows y=0..platform_height-1 are bottom-up; canvas is
        # top-down, so grid row y occupies canvas rows
        # [canvas_height - (y+1)*sy_int, canvas_height - y*sy_int).
        for y in range(sim.platform_height):
            y_top = max(0, canvas_height - (y + 1) * sy_int)
            y_bot = min(canvas_height, canvas_height - y * sy_int)
            if y_top < y_bot:
                img[y_top:y_bot, :x_left] = [180, 180, 180, 255]
                img[y_top:y_bot, x_right:] = [180, 180, 180, 255]
        # Ground line in the gap (thin marker, ~half a grid cell tall)
        ground_thick = max(1, sy_int // 2 + 1)
        img[canvas_height - ground_thick:canvas_height, x_left:x_right] = [160, 140, 120, 255]

    return img


def canvas_to_pixels(canvas_result, evaluator_obj, sim_type, material_choice=1):
    """Convert canvas RGBA data to a pixel array for evaluation.

    Returns (pixels, clipped_count): the rasterized grid and the number of
    material pixels removed because they fell outside ``design_mask``.
    """
    if canvas_result is None or canvas_result.image_data is None:
        return None, 0

    rgba = canvas_result.image_data  # (canvas_h, canvas_w, 4)
    grid_w = evaluator_obj.grid_width
    grid_h = evaluator_obj.grid_height

    canvas_h, canvas_w = rgba.shape[:2]
    block_h = canvas_h / grid_h
    block_w = canvas_w / grid_w

    pixels = np.zeros((grid_h, grid_w), dtype=np.int32)

    for gy in range(grid_h):
        for gx in range(grid_w):
            y0 = int(gy * block_h)
            y1 = int((gy + 1) * block_h)
            x0 = int(gx * block_w)
            x1 = int((gx + 1) * block_w)
            block = rgba[y0:y1, x0:x1]
            alpha = block[:, :, 3]
            # Presence-based fill: any solidly-drawn pixel marks the cell.
            drawn = alpha > 128
            if not np.any(drawn):
                continue
            r = block[:, :, 0][drawn]
            g = block[:, :, 1][drawn]
            b = block[:, :, 2][drawn]
            mean_r = float(np.mean(r))
            mean_g = float(np.mean(g))
            mean_b = float(np.mean(b))
            if sim_type == 'Bridge':
                if mean_b > mean_r + 30:
                    pixels[gy, gx] = 1
                elif mean_r > mean_b + 30:
                    pixels[gy, gx] = 2
                else:
                    pixels[gy, gx] = material_choice
            else:
                pixels[gy, gx] = 1

    # Flip vertically: canvas top-down -> grid bottom-up
    pixels = np.flipud(pixels)

    # Clip to the evaluator's design mask so stray strokes in forbidden
    # regions (platform / boundary buffer) don't invalidate the design.
    clipped = 0
    design_mask = getattr(evaluator_obj, 'design_mask', None)
    if design_mask is not None:
        outside = (pixels > 0) & (~design_mask)
        clipped = int(np.sum(outside))
        if clipped:
            pixels[outside] = 0

    return pixels, clipped


# -- Export helpers --
def history_to_csv(history):
    """Convert history list of dicts to CSV string.

    Uses csv.writer for proper quoting -- free-text fields such as the LLM
    agent's parse_failure_cause can contain commas (e.g. "Expected 64 rows,
    got 60"), which a naive join would spill into extra columns.
    """
    if not history:
        return ""
    keys = list(history[0].keys())
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator='\n')
    writer.writerow(keys)
    for row in history:
        writer.writerow([row.get(k, '') for k in keys])
    return buf.getvalue()


def metrics_to_json(metrics):
    """Convert metrics dict to JSON string, handling numpy types and nested dicts."""
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(convert(k)) if isinstance(k, (np.integer, np.floating)) else k: convert(v)
                    for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(x) for x in obj]
        return obj

    return json.dumps(convert(metrics), indent=2, default=str)


# =============================================================
# Main Streamlit App
# =============================================================
def main():
    st.set_page_config(page_title="Thesis Optimizer", layout="wide")
    init_session_state()

    st.title("Thesis Optimizer")

    # -- Sidebar --
    with st.sidebar:
        st.header("Configuration")

        mode_options = ["Optimization", "Manual Design", "Cross-Simulation", "Run Browser"]
        if st.session_state.mode_override in mode_options:
            st.session_state['sidebar_mode'] = st.session_state.mode_override
            st.session_state.mode_override = None
        mode = st.radio("Mode", mode_options, key='sidebar_mode')

        sim_type = st.selectbox("Simulation", ["Bridge", "Wing (Fluid Dynamics)"])
        sim_label = 'Bridge' if sim_type == 'Bridge' else 'Wing'

        grid_preset = st.selectbox("Grid Size", list(GRID_PRESETS.keys()))
        grid_width, grid_height = GRID_PRESETS[grid_preset]

        st.subheader("Simulation Parameters")
        sim_params = {}
        sim_params['max_material_fraction'] = st.slider(
            "Max Material Fraction", 0.01, 0.25, 0.1, 0.01)
        if sim_label == 'Wing':
            sim_params['reynolds_number'] = st.slider(
                "Reynolds Number", 10.0, 500.0, 100.0, 10.0)
            sim_params['max_iterations'] = st.number_input(
                "LBM Max Iterations", 500, 20000, 5000, 500)

        opt_type = None
        opt_params = {}

        if mode == "Optimization":
            st.subheader("Optimizer")
            opt_type = st.selectbox(
                "Optimizer Type",
                ["Genetic Algorithm", "Simulated Annealing", "LLM Agent"])

            # Objective set: single, or a simulation-appropriate Pareto pair.
            # Bridge: load+cost / load+wind. Wing: lift+drag.
            if sim_label == 'Bridge':
                obj_options = {
                    'Single (load capacity)': 'single',
                    'Pareto: load + cost (bridge-only)': 'load_cost',
                    'Pareto: load + wind safety (cross-sim)': 'load_wind',
                }
            else:  # Wing
                obj_options = {
                    'Single (lift-to-drag ratio)': 'single',
                    'Pareto: lift + drag (wing-only)': 'lift_drag',
                }
            obj_label = st.selectbox("Objective Set", list(obj_options.keys()))
            objective_set = obj_options[obj_label]
            opt_params['objective_set'] = objective_set

            if opt_type in ["Genetic Algorithm", "Simulated Annealing"]:
                # Force parametric representation for Pareto modes (pixel-mode
                # multi-objective is too noisy at present scope).
                if objective_set != 'single':
                    opt_params['representation'] = 'parametric'
                    st.caption("Representation forced to 'parametric' for Pareto modes.")
                else:
                    opt_params['representation'] = st.selectbox(
                        "Representation", ["parametric", "pixel"])

            if opt_type == "Genetic Algorithm":
                opt_params['population_size'] = st.number_input(
                    "Population Size", 10, 200, 30, 10)
                opt_params['mutation_rate'] = st.slider(
                    "Mutation Rate", 0.01, 0.5, 0.05, 0.01)
                cpu_max = max(1, os.cpu_count() or 1)
                opt_params['n_workers'] = st.number_input(
                    "Workers", 1, cpu_max, 1, 1,
                    help=(
                        "Parallel candidate evaluations per generation. "
                        "Most useful for cross-simulation and large-grid runs. "
                        "Default 1 keeps runs bit-for-bit reproducible across worker counts."
                    ))

            elif opt_type == "Simulated Annealing":
                opt_params['cooling_rate'] = st.slider(
                    "Cooling Rate", 0.8, 0.999, 0.97, 0.005)

            elif opt_type == "LLM Agent":
                provider_label = st.selectbox(
                    "Provider", ["Claude (Anthropic)", "OpenRouter (gpt-oss)"])
                if provider_label.startswith("Claude"):
                    opt_params['provider'] = 'anthropic'
                    opt_params['model'] = st.selectbox(
                        "Model", ['claude-sonnet-4-6', 'claude-haiku-4-5-20251001', 'claude-opus-4-8'])
                    if not os.environ.get('ANTHROPIC_API_KEY'):
                        st.warning("ANTHROPIC_API_KEY not set. LLM Agent will fail.")
                else:
                    opt_params['provider'] = 'openai'
                    opt_params['model'] = st.selectbox(
                        "Model", ['openai/gpt-oss-120b', 'openai/gpt-oss-20b'])
                    opt_params['reasoning_effort'] = st.selectbox(
                        "Reasoning effort", ['low', 'medium', 'high'], index=1,
                        help="gpt-oss reasoning depth. Higher = more thorough but "
                             "slower and more tokens. Fixed across a run for fair comparison.")
                    if not (os.environ.get('OPENROUTER_API_KEY') or os.environ.get('OPENAI_API_KEY')):
                        st.warning("Neither OPENROUTER_API_KEY nor OPENAI_API_KEY is set. LLM Agent will fail.")

            opt_params['max_generations'] = st.number_input(
                "Max Generations", 1, 1000, 20, 1)

            # Pareto-specific controls for the slow load+wind path
            if objective_set == 'load_wind':
                with st.expander("Wind objective (LBM)", expanded=True):
                    opt_params['wind_reynolds'] = st.slider(
                        "Wind Reynolds", 10.0, 300.0, 80.0, 10.0,
                        help="Reynolds number used for wind stress evaluation each iteration.")
                    opt_params['wind_lbm_max_iter'] = st.number_input(
                        "Wind LBM Max Iter", 200, 5000, 2000, 200,
                        help="Lower = faster but less converged wind force estimates.")

            # Advanced parametric controls. Only meaningful for bridge + parametric on GA/SA.
            show_thickness_advanced = (
                sim_label == 'Bridge'
                and opt_type in ('Genetic Algorithm', 'Simulated Annealing')
                and opt_params.get('representation') == 'parametric'
            )
            if show_thickness_advanced:
                with st.expander("Advanced (parametric bridge)"):
                    defaults = get_thickness_range((grid_height, grid_width))
                    overrides = {}
                    st.caption("Auto-scaled from grid size. Override here to experiment.")
                    # Suffix keys with grid dims so widget state resets when
                    # the user picks a different grid (otherwise values from
                    # the previous grid would silently apply to the new one).
                    grid_key = f'{grid_width}x{grid_height}'
                    overrides['spanning_min'] = st.number_input(
                        "Spanning thickness min", 1, 50, defaults['spanning_min'], 1,
                        key=f'ovr_span_min_{grid_key}')
                    overrides['spanning_max'] = st.number_input(
                        "Spanning thickness max", 1, 50, defaults['spanning_max'], 1,
                        key=f'ovr_span_max_{grid_key}')
                    overrides['support_min'] = st.number_input(
                        "Support thickness min", 1, 50, defaults['support_min'], 1,
                        key=f'ovr_sup_min_{grid_key}')
                    overrides['support_max'] = st.number_input(
                        "Support thickness max", 1, 50, defaults['support_max'], 1,
                        key=f'ovr_sup_max_{grid_key}')
                    overrides['mutation_clip_max'] = st.number_input(
                        "Mutation clip max", 1, 100, defaults['mutation_clip_max'], 1,
                        key=f'ovr_clip_max_{grid_key}')
                    overrides['mutation_step'] = st.number_input(
                        "Mutation step", 1, 20, defaults['mutation_step'], 1,
                        key=f'ovr_step_{grid_key}')
                    # Only pass overrides that differ from defaults so we keep the run
                    # metadata clean
                    diff = {k: v for k, v in overrides.items() if v != defaults[k]}
                    if diff:
                        opt_params['thickness_overrides'] = diff

            st.subheader("Monitoring")
            st.session_state.snapshot_interval = st.number_input(
                "Snapshot every N generations", 1, 100,
                st.session_state.snapshot_interval, 1)

            seed_input = st.text_input("Random Seed (blank for none)", "")
            if seed_input.strip():
                try:
                    opt_params['random_seed'] = int(seed_input)
                except ValueError:
                    st.warning("Seed must be an integer.")

            # Start / Stop buttons
            col1, col2 = st.columns(2)
            with col1:
                start_disabled = st.session_state.running
                if st.button("Start", disabled=start_disabled, use_container_width=True):
                    launch_optimization(
                        sim_label, grid_width, grid_height, sim_params,
                        opt_type, opt_params)
                    st.rerun()
            with col2:
                stop_disabled = not st.session_state.running
                if st.button("Stop", disabled=stop_disabled, use_container_width=True):
                    if st.session_state.stop_event is not None:
                        st.session_state.stop_event.set()

    # -- Main area --
    # Each render path gets its own keyed container so Streamlit treats them
    # as distinct DOM subtrees. Without unique keys, the diff between a long
    # view (_render_results, ~15 widgets) and a short one (_render_running,
    # ~5 widgets) can leave trailing widgets mounted from the previous view.
    if mode == "Manual Design":
        with st.container(key=f"mode_manual_{sim_label}"):
            _render_manual_mode(sim_label, grid_width, grid_height, sim_params)
    elif mode == "Cross-Simulation":
        with st.container(key="mode_cross_sim"):
            _render_cross_sim_mode()
    elif mode == "Run Browser":
        with st.container(key="mode_run_browser"):
            _render_run_browser()
    elif st.session_state.running:
        active_label = st.session_state.sim_label_active or sim_label
        active_opt = st.session_state.opt_type_active or opt_type
        with st.container(key=f"mode_running_{active_label}"):
            _render_running(active_opt, active_label)
    elif st.session_state.best_solution is not None:
        active_label = st.session_state.sim_label_active or sim_label
        active_opt = st.session_state.opt_type_active or opt_type
        with st.container(key=f"mode_results_{active_label}"):
            _render_results(active_label, active_opt)
    elif st.session_state.error_msg:
        with st.container(key="mode_error"):
            st.error(f"Optimization failed: {st.session_state.error_msg}")
    else:
        with st.container(key="mode_idle"):
            st.info("Configure parameters in the sidebar and click Start to begin optimization.")


def _render_running(opt_type, sim_label):
    """Render the live progress view during optimization."""
    optimizer = st.session_state.optimizer
    evaluator_obj = st.session_state.evaluator_obj
    status = st.session_state.thread_status
    if optimizer is None:
        return

    # Absorb any terminal state from the worker thread
    if status is not None and status.get('finished'):
        st.session_state.running = False
        if status.get('state') == 'error':
            st.session_state.error_msg = status.get('error')

    history = optimizer.get_history()
    st.session_state.history = history

    n_done = len(history)
    max_gen = st.session_state.max_gen
    progress = min(n_done / max(max_gen, 1), 1.0)
    st.progress(progress, text=f"Generation {n_done} / {max_gen}")

    current_best = optimizer.best_fitness
    objective_set = st.session_state.get('objective_set', 'single')
    if objective_set in MULTI_OBJECTIVE_SETS and history:
        last = history[-1]
        front_size = len(last.get('pareto_front', []))
        hv = last.get('hypervolume_2d', 0.0)
        headline_label, headline_value = _pareto_headline_metric(
            objective_set, last.get('pareto_front', []), current_best)
        m1, m2, m3 = st.columns(3)
        m1.metric(headline_label, headline_value)
        m2.metric("Pareto Front Size", front_size)
        m3.metric("Hypervolume (2D)", f"{hv:.4f}")
    else:
        st.metric("Best Fitness", f"{current_best:.4f}")

    if st.session_state.error_msg:
        st.error(f"Error: {st.session_state.error_msg}")

    # Live fitness plot + live thumbnail
    col_plot, col_thumb = st.columns([2, 1])
    with col_plot:
        if history:
            if objective_set in MULTI_OBJECTIVE_SETS:
                fig = plot_pareto_2d(history, objective_set)
            else:
                fig = plot_fitness_history(history, opt_type)
            if fig:
                st.pyplot(fig)
                plt.close(fig)
    with col_thumb:
        if optimizer.best_solution is not None and evaluator_obj is not None:
            fig = render_thumbnail(optimizer.best_solution, sim_label, evaluator_obj)
            st.pyplot(fig)
            plt.close(fig)
            if objective_set in MULTI_OBJECTIVE_SETS:
                last_front = history[-1].get('pareto_front', []) if history else []
                label, value = _pareto_headline_metric(objective_set, last_front, current_best)
                st.caption(f"{label}: {value}")
            else:
                st.caption(f"Best so far: {current_best:.4f}")

    # Disk-archived snapshot
    sm = st.session_state.snapshot_manager
    if sm is not None and evaluator_obj is not None:
        sm.maybe_snapshot(optimizer, evaluator_obj, sim_label)

    # Store best solution snapshot
    if optimizer.best_solution is not None:
        st.session_state.best_solution = optimizer.best_solution.copy()
        st.session_state.best_fitness = optimizer.best_fitness

    # Auto-refresh until the worker signals finished
    if st.session_state.running:
        time.sleep(2)
    st.rerun()


def _render_results(sim_label, opt_type):
    """Render final results after optimization completes."""
    if st.session_state.error_msg:
        st.error(f"Optimization failed: {st.session_state.error_msg}")
        st.subheader("Partial Results")
    else:
        st.subheader("Optimization Complete")

    solution = st.session_state.best_solution
    evaluator_obj = st.session_state.evaluator_obj
    optimizer = st.session_state.optimizer

    if evaluator_obj is None or solution is None:
        st.warning("No results available.")
        return

    # Finalize run metadata once
    sm = st.session_state.snapshot_manager
    if sm is not None and not st.session_state.results_finalized:
        final_hist = optimizer.get_history() if optimizer else st.session_state.history
        sm.finalize(final_hist, optimizer=optimizer)
        st.session_state.results_finalized = True

    history = optimizer.get_history() if optimizer else st.session_state.history
    objective_set = st.session_state.get('objective_set', 'single')

    if objective_set in MULTI_OBJECTIVE_SETS and history:
        last = history[-1]
        front_size = len(last.get('pareto_front', []))
        hv = last.get('hypervolume_2d', 0.0)
        headline_label, headline_value = _pareto_headline_metric(
            objective_set, last.get('pareto_front', []), st.session_state.best_fitness)
        m1, m2, m3 = st.columns(3)
        m1.metric(headline_label, headline_value)
        m2.metric("Pareto Front Size", front_size)
        m3.metric("Hypervolume (2D)", f"{hv:.4f}")
    else:
        st.metric("Best Fitness", f"{st.session_state.best_fitness:.4f}")

    # Render the best-solution plot once and cache the PNG. Without caching,
    # every rerun (e.g. clicks on the interactive Pareto chart) re-evaluates
    # the bridge, which is wasteful and can hit numerically marginal cases in
    # the static solver that crash on a re-solve of an already-evaluated design.
    # Key on (pixels, evaluator identity) so that loading a different run with
    # coincidentally identical pixels doesn't display the previous render.
    sol_key = (solution.tobytes(), id(evaluator_obj))
    cached = st.session_state.get('_results_solution_png')
    if cached is None or cached[0] != sol_key:
        fig = plot_solution(evaluator_obj, solution, sim_label)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
        plt.close(fig)
        cached = (sol_key, buf.getvalue())
        st.session_state['_results_solution_png'] = cached
    st.image(cached[1], width='stretch')

    # Fitness history (or Pareto front for multi-objective runs)
    if history:
        if objective_set in MULTI_OBJECTIVE_SETS:
            front = optimizer.get_pareto_front() if optimizer else []
            if not front:
                st.info("No Pareto front to display.")
            else:
                designs = [d for d, _ in front]
                objectives = np.array([o for _, o in front])
                # Sort by f1 so the trace order matches the design list. This
                # lets point_index / point_number serve as a fallback if
                # customdata isn't carried through the click event payload.
                order = np.argsort(objectives[:, 0])
                designs = [designs[i] for i in order]
                objectives = objectives[order]
                p_fig, front_cn = plot_pareto_2d_plotly(
                    objectives, objective_set, history=history)
                col_plot, col_side = st.columns([2, 1])
                with col_plot:
                    event = st.plotly_chart(
                        p_fig,
                        key="results_pareto",
                        on_select="rerun",
                        selection_mode=("points",),
                        theme=None,
                    )
                with col_side:
                    idx = _selected_pareto_index(event, len(designs),
                                                 front_curve_number=front_cn)
                    if idx is not None:
                        thumb = render_thumbnail(designs[idx], sim_label, evaluator_obj)
                        st.pyplot(thumb)
                        plt.close(thumb)
                        f1 = float(objectives[idx, 0])
                        x_short, y_short = PARETO_SHORT[objective_set]
                        f2_negated = PARETO_DISPLAY[objective_set][2]
                        f2_disp = (-float(objectives[idx, 1]) if f2_negated
                                   else float(objectives[idx, 1]))
                        st.caption(f"Point {idx}: {x_short}={f1:.4f}, {y_short}={f2_disp:.4f}")
                    else:
                        st.caption("Click a point on the front to view its design.")
                hv_fig = plot_hypervolume_history(history)
                if hv_fig:
                    st.pyplot(hv_fig)
                    plt.close(hv_fig)
        else:
            fig = plot_fitness_history(history, opt_type)
            if fig:
                st.pyplot(fig)
                plt.close(fig)

    # Detailed metrics
    metrics = evaluator_obj.get_metrics()
    st.subheader("Detailed Metrics")
    st.json(metrics_to_json(metrics))

    # Export
    st.subheader("Export")
    col1, col2 = st.columns(2)
    with col1:
        if history:
            csv_data = history_to_csv(history)
            st.download_button(
                "Download History (CSV)",
                csv_data,
                file_name="optimization_history.csv",
                mime="text/csv",
            )
    with col2:
        if metrics:
            json_data = metrics_to_json(metrics)
            st.download_button(
                "Download Metrics (JSON)",
                json_data,
                file_name="optimization_metrics.json",
                mime="application/json",
            )

    # Bridge-only: offer cross-simulation handoff
    if sim_label == 'Bridge':
        if st.button("Test in fluid sim"):
            st.session_state.cross_sim_source = ('session', solution.copy())
            st.session_state.mode_override = "Cross-Simulation"
            st.rerun()

    # Snapshot gallery
    run_dir = st.session_state.run_dir
    if run_dir is not None:
        entries = list_snapshots(run_dir)
        if entries:
            st.subheader("Design Evolution Snapshots")
            cols = st.columns(4)
            for i, entry in enumerate(entries):
                with cols[i % 4]:
                    st.image(
                        str(entry['png_path']),
                        caption=f"Gen {entry['generation']} - fit {entry['fitness']:.4f}",
                    )


def _render_manual_mode(sim_label, grid_width, grid_height, sim_params):
    """Render the manual drawing mode."""
    st.subheader("Manual Design")

    # Create evaluator for this configuration
    evaluator_obj = create_evaluator(sim_label, grid_width, grid_height, sim_params)

    # Canvas size (4x scale for drawing resolution)
    scale = 4
    canvas_width = grid_width * scale
    canvas_height = grid_height * scale

    material_choice = 1
    if sim_label == 'Bridge':
        material_choice_label = st.radio(
            "Drawing Material", ["Material A (blue)", "Material B (red)"])
        material_choice = 1 if 'A' in material_choice_label else 2
        stroke_color = "#3366CC" if material_choice == 1 else "#CC3333"
    else:
        stroke_color = "#000000"

    brush_cells = st.slider("Brush Size (grid cells)", 1, 5, 2)
    stroke_width_canvas = max(brush_cells * scale, 3)

    # Background image
    bg_image = make_background_image(evaluator_obj, sim_label, canvas_width, canvas_height)

    try:
        from streamlit_drawable_canvas import st_canvas
    except ImportError:
        st.error("streamlit-drawable-canvas-fix not installed. "
                 "Run: pip install streamlit-drawable-canvas-fix")
        return

    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=stroke_width_canvas,
        stroke_color=stroke_color,
        background_image=Image.fromarray(bg_image, 'RGBA'), # pyright: ignore[reportArgumentType]  
        height=canvas_height,
        width=canvas_width,
        drawing_mode="freedraw",
        key=f"manual_canvas_{sim_label}",
    )

    if st.button("Evaluate Design"):
        pixels, clipped = canvas_to_pixels(
            canvas_result, evaluator_obj, sim_label, material_choice)
        if pixels is None or np.sum(pixels > 0) == 0:
            st.warning("No design detected. Draw on the canvas first.")
        else:
            fitness = evaluator_obj.evaluate(pixels)
            metrics = evaluator_obj.get_metrics()
            st.session_state.manual_results = {
                'fitness': fitness,
                'metrics': metrics,
                'pixels': pixels,
                'evaluator': evaluator_obj,
                'sim_label': sim_label,
                'clipped': clipped,
            }

    # Show manual results
    results = st.session_state.manual_results
    if results and results.get('evaluator') is not None:
        st.metric("Fitness", f"{results['fitness']:.4f}")
        clipped = results.get('clipped', 0)
        if clipped > 0:
            st.caption(
                f"Note: {clipped} pixel(s) drawn in forbidden regions were removed.")
        fig = plot_solution(results['evaluator'], results['pixels'], results['sim_label'])
        st.pyplot(fig)
        plt.close(fig)
        st.json(metrics_to_json(results['metrics']))


def _render_cross_sim_mode():
    """Render the bridge-to-fluid cross-simulation mode."""
    st.subheader("Bridge -> Fluid Cross-Simulation")
    st.caption(
        "Drops the bridge design directly into a fluid simulation of the same "
        "grid dimensions. Any non-zero pixel becomes an obstacle. Wind blows "
        "left to right past the bridge structure."
    )

    # Source selection
    source_options = ["Session best", "Upload .npy", "Manual design"]
    default_source_idx = 0
    pre = st.session_state.cross_sim_source
    if pre is not None:
        default_source_idx = {'session': 0, 'upload': 1, 'manual': 2}.get(pre[0], 0)
    source = st.radio("Design Source", source_options, index=default_source_idx)

    design = None
    src_grid_shape = None

    if source == "Session best":
        if pre is not None and pre[0] == 'session':
            design = pre[1]
        elif st.session_state.best_solution is not None and st.session_state.sim_label_active == 'Bridge':
            design = st.session_state.best_solution.copy()
        if design is None:
            st.warning("No bridge design found in session. Run a bridge optimization first.")
            return
        src_grid_shape = design.shape

    elif source == "Upload .npy":
        uploaded = st.file_uploader("Upload a .npy bridge design", type=['npy'])
        if uploaded is not None:
            try:
                design = np.load(uploaded)
                src_grid_shape = design.shape
                if design.ndim != 2:
                    st.error(f"Expected 2D array, got shape {design.shape}.")
                    return
            except Exception as e:
                st.error(f"Failed to load .npy: {e}")
                return
        else:
            st.info("Upload a .npy file to continue.")
            return

    else:  # Manual design
        mr = st.session_state.manual_results
        if mr is None or mr.get('sim_label') != 'Bridge':
            st.warning("No manual bridge design found. Go to Manual Design mode and evaluate a bridge first.")
            return
        design = mr['pixels']
        src_grid_shape = design.shape

    src_h, src_w = src_grid_shape
    st.info(f"Bridge design loaded: {src_w} x {src_h}")

    # Cross-sim controls
    st.subheader("Cross-Sim Parameters")
    c1, c2 = st.columns(2)
    with c1:
        reynolds = st.slider("Reynolds Number", 10.0, 500.0, 100.0, 10.0)
    with c2:
        max_iter = st.number_input("LBM Max Iterations", 500, 20000, 5000, 500)

    if st.button("Run Cross-Simulation"):
        with st.spinner("Validating bridge and running fluid sim..."):
            bridge_opt = BridgeOptimizer(grid_width=src_w, grid_height=src_h)
            is_valid, bridge_metrics = evaluate_bridge(bridge_opt, design)
            if not is_valid:
                st.error(f"Bridge design is invalid: {bridge_metrics.get('reason', 'unknown')}")
                return

            results = run_cross_simulation(
                design=design,
                reynolds=float(reynolds),
                max_iter=int(max_iter),
            )

            # Compute per-pixel wind forces in fluid (centered) coords, then
            # translate them back to the bridge's native coords for stress
            # analysis with the bridge's actual abutment/ground supports.
            fx_fluid, fy_fluid = compute_wind_forces(results['simulation'], results['obstacle'])
            fx_field = translate_field_to_bridge_coords(fx_fluid, results['offset'])
            fy_field = translate_field_to_bridge_coords(fy_fluid, results['offset'])
            wind_stress = evaluate_wind_stress(bridge_opt, design, fx_field, fy_field)

            results['bridge_metrics'] = bridge_metrics
            results['bridge_design'] = design.copy()
            results['bridge_geometry'] = {
                'grid_width': src_w,
                'grid_height': src_h,
                'platform_height': bridge_opt.platform_height,
                'gap_start_x': bridge_opt.gap_start_x,
                'gap_end_x': bridge_opt.gap_end_x,
            }
            results['wind_stress'] = wind_stress
            results['wind_force_field'] = {'fx': fx_field, 'fy': fy_field}
            st.session_state.cross_sim_results = results

    results = st.session_state.cross_sim_results
    if results is None:
        return

    # Results view
    st.subheader("Cross-Simulation Results")
    obstacle = results['obstacle']
    sim = results['simulation']

    # Bridge design with platform/ground context
    bdesign = results.get('bridge_design')
    bgeom = results.get('bridge_geometry')
    if bdesign is not None and bgeom is not None:
        fig_bridge, ax = plt.subplots(figsize=(8, 3))
        vis = np.full((bgeom['grid_height'], bgeom['grid_width'], 3), 0.95)
        vis[:bgeom['platform_height'], :bgeom['gap_start_x']] = [0.4, 0.4, 0.4]
        vis[:bgeom['platform_height'], bgeom['gap_end_x']:] = [0.4, 0.4, 0.4]
        vis[0:1, bgeom['gap_start_x']:bgeom['gap_end_x']] = [0.6, 0.5, 0.4]
        vis[bdesign == 1] = [0.2, 0.4, 0.8]
        vis[bdesign == 2] = [0.8, 0.2, 0.2]
        ax.imshow(vis, origin='lower', aspect='equal')
        ax.set_title('Bridge Design')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        st.pyplot(fig_bridge)
        plt.close(fig_bridge)

    fig_vel, ax = plt.subplots(figsize=(8, 3))
    try:
        ux, uy = sim.get_velocity_field()
        vmag = np.sqrt(ux**2 + uy**2)
        im = ax.imshow(vmag, cmap='viridis', origin='lower', aspect='equal')
        ax.contour(obstacle, levels=[0.5], colors='white', linewidths=1)
        plt.colorbar(im, ax=ax)
        ax.set_title('Velocity Magnitude (with bridge silhouette)')
    except Exception as e:
        st.warning(f"Velocity field not available: {e}")
    st.pyplot(fig_vel)
    plt.close(fig_vel)

    # Wind stress field on the bridge structure
    wind_stress = results.get('wind_stress')
    if wind_stress is not None:
        fig_stress, ax = plt.subplots(figsize=(8, 3))
        stress = wind_stress['stress_field']
        masked_stress = np.where(bdesign > 0, stress, np.nan) if bdesign is not None else stress
        im = ax.imshow(masked_stress, cmap='hot', origin='lower', aspect='equal')
        plt.colorbar(im, ax=ax, label='stress')
        ax.set_title('Bridge Stress Field under Wind Load')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        st.pyplot(fig_stress)
        plt.close(fig_stress)

    fluid_metrics = results['fluid_metrics']
    bridge_metrics = results.get('bridge_metrics', {})

    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        st.markdown("**Bridge (static load)**")
        st.json(metrics_to_json(bridge_metrics))
    with cc2:
        st.markdown("**Wind stress on bridge**")
        if wind_stress is not None:
            survived = wind_stress['survived']
            badge = "PASS" if survived else "FAIL"
            st.markdown(f"**Outcome:** {badge}")
            st.json(metrics_to_json({
                'max_stress': wind_stress['max_stress'],
                'max_stress_ratio': wind_stress['max_stress_ratio'],
                'safety_margin': wind_stress['safety_margin'],
                'survived': survived,
            }))
        else:
            st.write("(not computed)")
    with cc3:
        st.markdown("**Fluid diagnostics**")
        st.json(metrics_to_json({
            'lift_force': fluid_metrics.get('lift_force', 0.0),
            'drag_force': fluid_metrics.get('drag_force', 0.0),
            'mean_velocity': fluid_metrics.get('mean_velocity', 0.0),
            'iterations': fluid_metrics.get('iterations', 0),
            'converged': fluid_metrics.get('converged', False),
        }))

    export = {
        'grid': list(results['grid']),
        'reynolds': results['reynolds'],
        'bridge_metrics': bridge_metrics,
        'fluid_metrics': fluid_metrics,
    }
    if wind_stress is not None:
        export['wind_stress'] = {
            'max_stress': wind_stress['max_stress'],
            'max_stress_ratio': wind_stress['max_stress_ratio'],
            'safety_margin': wind_stress['safety_margin'],
            'survived': wind_stress['survived'],
        }
    st.download_button(
        "Download Cross-Sim Results (JSON)",
        metrics_to_json(export),
        file_name="cross_sim_results.json",
        mime="application/json",
    )


def _render_run_browser():
    """Browse and load past optimization runs from v3/runs/."""
    st.subheader("Run Browser")
    st.caption(
        "Browse historical optimization runs stored in v3/runs/<timestamp>/. "
        "Select a run to inspect its trajectory, snapshots, and metadata."
    )

    runs_dir = Path(v3_dir) / 'runs'
    runs = list_runs(runs_dir)
    if not runs:
        st.info(f"No runs found in {runs_dir}. Run an optimization first.")
        return

    # Filters
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        sim_filter = st.selectbox("Sim type", ["All"] + sorted({r['sim_type'] for r in runs}))
    with fc2:
        opt_filter = st.selectbox("Opt type", ["All"] + sorted({r['opt_type'] for r in runs}))
    with fc3:
        grids = sorted({f"{r['grid'][0]}x{r['grid'][1]}" for r in runs})
        grid_filter = st.selectbox("Grid", ["All"] + grids)
    with fc4:
        objs = sorted({r['objective_set'] for r in runs})
        obj_filter = st.selectbox("Objective", ["All"] + objs)

    filtered = [
        r for r in runs
        if (sim_filter == "All" or r['sim_type'] == sim_filter)
        and (opt_filter == "All" or r['opt_type'] == opt_filter)
        and (grid_filter == "All" or f"{r['grid'][0]}x{r['grid'][1]}" == grid_filter)
        and (obj_filter == "All" or r['objective_set'] == obj_filter)
    ]

    if not filtered:
        st.info("No runs match the selected filters.")
        return

    # Build a label per run for the selector
    def _label(r):
        suffix = " [INCOMPLETE]" if r['incomplete'] else ""
        if r['objective_set'] != 'single':
            extra = f"  pareto={r['pareto_size']}" if r['pareto_size'] else "  pareto=?"
        else:
            extra = f"  fitness={r['final_fitness']:.3f}"
        return (f"{r['timestamp']}  {r['sim_type']:6s}  {r['opt_type']:18s}  "
                f"{r['grid'][0]}x{r['grid'][1]}  gens={r['generations']}{extra}{suffix}")

    labels = [_label(r) for r in filtered]
    idx = st.selectbox("Select Run", range(len(filtered)), format_func=lambda i: labels[i])
    run = filtered[idx]
    meta = run['metadata']

    # Header
    st.markdown(
        f"### {run['timestamp']}\n"
        f"- Simulation: **{run['sim_type']}**, Optimizer: **{run['opt_type']}**\n"
        f"- Grid: {run['grid'][0]}x{run['grid'][1]}, Generations: {run['generations']}\n"
        f"- Objective set: `{run['objective_set']}`"
    )
    if run['incomplete']:
        st.warning("This run did not finalize (no end_time). Trajectory may be partial.")

    # Plot the trajectory
    history = meta.get('history') or []
    if history:
        if run['objective_set'] in MULTI_OBJECTIVE_SETS:
            archive = load_final_pareto(run['path'])
            if archive is not None:
                designs, objectives = archive
                # Sort by f1 so trace order matches the design list (see comment
                # in _render_results for why this matters for the click event).
                order = np.argsort(objectives[:, 0])
                designs = designs[order]
                objectives = objectives[order]
                p_fig, front_cn = plot_pareto_2d_plotly(
                    objectives, run['objective_set'], history=history)
                col_plot, col_side = st.columns([2, 1])
                with col_plot:
                    event = st.plotly_chart(
                        p_fig,
                        key=f"browser_pareto_{run['timestamp']}",
                        on_select="rerun",
                        selection_mode=("points",),
                        theme=None,
                    )
                with col_side:
                    sel_idx = _selected_pareto_index(event, len(designs),
                                                     front_curve_number=front_cn)
                    if sel_idx is not None:
                        sim_params = meta.get('sim_params', {})
                        grid_w, grid_h = run['grid'][0], run['grid'][1]
                        # Hashable key for st.cache_resource. sim_params holds
                        # only scalars (sliders / number inputs), so a sorted
                        # items tuple is safe to hash.
                        ev = _browser_evaluator(
                            run['sim_type'], grid_w, grid_h,
                            tuple(sorted(sim_params.items())))
                        thumb = render_thumbnail(designs[sel_idx], run['sim_type'], ev)
                        st.pyplot(thumb)
                        plt.close(thumb)
                        f1 = float(objectives[sel_idx, 0])
                        x_short, y_short = PARETO_SHORT[run['objective_set']]
                        f2_negated = PARETO_DISPLAY[run['objective_set']][2]
                        f2_disp = (-float(objectives[sel_idx, 1]) if f2_negated
                                   else float(objectives[sel_idx, 1]))
                        st.caption(f"Point {sel_idx}: {x_short}={f1:.4f}, {y_short}={f2_disp:.4f}")
                    else:
                        st.caption("Click a point on the front to view its design.")
                hv_fig = plot_hypervolume_history(history)
                if hv_fig:
                    st.pyplot(hv_fig)
                    plt.close(hv_fig)
            else:
                # Older runs without final_pareto.npz: fall back to the static plot.
                fig = plot_pareto_2d(history, run['objective_set'])
                if fig:
                    st.pyplot(fig)
                    plt.close(fig)
        else:
            fig = plot_fitness_history(history, run['opt_type'])
            if fig:
                st.pyplot(fig)
                plt.close(fig)

    # Snapshot gallery
    snaps = list_snapshots(run['path'])
    if snaps:
        st.markdown("**Snapshots**")
        cols_per_row = 4
        for i in range(0, len(snaps), cols_per_row):
            cols = st.columns(cols_per_row)
            for col, snap in zip(cols, snaps[i:i + cols_per_row]):
                with col:
                    st.image(str(snap['png_path']), width='stretch',
                             caption=f"gen {snap['generation']} | f={snap['fitness']:.3f}")
    else:
        st.info("No snapshots saved for this run.")

    # Metadata
    with st.expander("Run metadata"):
        st.json(metrics_to_json(meta))

    # Actions
    st.markdown("**Actions**")
    ac1, ac2, ac3, ac4 = st.columns(4)
    latest_design_path = snaps[-1]['design_path'] if snaps else None
    with ac1:
        if st.button("Load best to session", disabled=latest_design_path is None,
                     use_container_width=True):
            design = np.load(latest_design_path)
            sim_params = meta.get('sim_params', {})
            grid_w, grid_h = run['grid'][0], run['grid'][1]
            evaluator_obj = create_evaluator(
                run['sim_type'], grid_w, grid_h, sim_params)
            # Re-run the simulation so plot_solution finds populated solver /
            # velocity-field state when it renders.
            evaluator_obj.evaluate(design)
            st.session_state.evaluator_obj = evaluator_obj
            st.session_state.optimizer = None
            st.session_state.snapshot_manager = None
            st.session_state.best_solution = design.copy()
            st.session_state.best_fitness = run['final_fitness']
            st.session_state.history = history
            st.session_state.sim_label_active = run['sim_type']
            st.session_state.opt_type_active = run['opt_type']
            st.session_state.results_finalized = True
            st.session_state.objective_set = run['objective_set']
            st.success("Loaded best design into session.")
    with ac2:
        if st.button("Send to Cross-Simulation",
                     disabled=(latest_design_path is None or run['sim_type'] != 'Bridge'),
                     use_container_width=True):
            design = np.load(latest_design_path)
            # Use 'session' so the Cross-Sim "Session best" handler picks up
            # the loaded design (it checks pre[0] == 'session').
            st.session_state.cross_sim_source = ('session', design.copy())
            st.session_state.mode_override = 'Cross-Simulation'
            st.rerun()
    with ac3:
        if history:
            csv = history_to_csv(history)
            st.download_button("Download history CSV", csv,
                               file_name=f"{run['timestamp']}_history.csv",
                               mime="text/csv", use_container_width=True)
    with ac4:
        st.download_button("Download metadata JSON", metrics_to_json(meta),
                           file_name=f"{run['timestamp']}_metadata.json",
                           mime="application/json", use_container_width=True)


if __name__ == '__main__':
    main()
