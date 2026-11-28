"""Streamlit-free configuration factory shared by the web UI and the headless
experiment runner.

Every function here was lifted verbatim from ``ui/app.py`` so the UI and the
batch runner construct simulations, optimizers, evaluator callables, and run
metadata through one code path and can never drift. This module imports nothing
from Streamlit or matplotlib; it relies on ``v3/src/main`` already being on
``sys.path`` (the UI and the runner both arrange that, mirroring the demos).
"""

from simulations.bridge_optimizer import BridgeOptimizer
from simulations.wing_optimizer import WingOptimizer
from optimizers import (GeneticAlgorithm, SimulatedAnnealing, LLMAgent, RandomSearch,
                        StopOptimization)
from optimizers.multi_objective import (
    BridgeLoadCostEvaluator,
    BridgeLoadWindEvaluator,
    WingLiftDragEvaluator,
)


# -- Grid presets (width x height) --
GRID_PRESETS = {
    'Small (128x64)': (128, 64),
    'Medium (256x128)': (256, 128),
    'Large (512x256)': (512, 256),
}


# Objective sets that run in multi-objective (Pareto) mode; everything else is
# single-objective. Defined once so every membership check agrees.
MULTI_OBJECTIVE_SETS = ('load_cost', 'load_wind', 'lift_drag')


# -- Factory functions --
def create_evaluator(sim_type, grid_width, grid_height, sim_params):
    """Create a BridgeOptimizer or WingOptimizer evaluator."""
    if sim_type == 'Bridge':
        return BridgeOptimizer(
            grid_width=grid_width,
            grid_height=grid_height,
            max_material_fraction=sim_params.get('max_material_fraction', 0.3),
        )
    else:
        return WingOptimizer(
            grid_width=grid_width,
            grid_height=grid_height,
            max_material_fraction=sim_params.get('max_material_fraction', 0.3),
            reynolds_number=sim_params.get('reynolds_number', 100.0),
            max_iterations=sim_params.get('max_iterations', 5000),
        )


def create_optimizer(opt_type, sim_type, grid_shape, opt_params, evaluator_obj):
    """Create a GA, SA, RandomSearch, or LLMAgent optimizer."""
    sim_key = 'bridge' if sim_type == 'Bridge' else 'wing'
    objective_set = opt_params.get('objective_set', 'single')
    multi_objective = objective_set in MULTI_OBJECTIVE_SETS

    if opt_type == 'Genetic Algorithm':
        return GeneticAlgorithm(
            simulation_type=sim_key,
            grid_shape=grid_shape,
            representation=opt_params.get('representation', 'parametric'),
            population_size=opt_params.get('population_size', 50),
            mutation_rate=opt_params.get('mutation_rate', 0.05),
            thickness_overrides=opt_params.get('thickness_overrides'),
            multi_objective=multi_objective,
            random_seed=opt_params.get('random_seed', None),
            n_workers=opt_params.get('n_workers', None),
        )

    elif opt_type == 'Simulated Annealing':
        return SimulatedAnnealing(
            simulation_type=sim_key,
            grid_shape=grid_shape,
            representation=opt_params.get('representation', 'parametric'),
            cooling_rate=opt_params.get('cooling_rate', 0.97),
            # Default 1e-6 preserves the UI's behaviour exactly; the headless
            # runner passes 0.0 so the temperature floor can never end a run
            # before its evaluation budget is spent.
            min_temperature=opt_params.get('min_temperature', 1e-6),
            thickness_overrides=opt_params.get('thickness_overrides'),
            multi_objective=multi_objective,
            random_seed=opt_params.get('random_seed', None),
        )

    elif opt_type == 'Random Search':
        if multi_objective:
            raise ValueError('Random Search is a single-objective control only')
        return RandomSearch(
            simulation_type=sim_key,
            grid_shape=grid_shape,
            representation=opt_params.get('representation', 'parametric'),
            thickness_overrides=opt_params.get('thickness_overrides'),
            random_seed=opt_params.get('random_seed', None),
        )

    else:  # LLM Agent
        sim = evaluator_obj.simulation
        if sim_key == 'bridge':
            simulation_config = {
                'gap_start': evaluator_obj.gap_start_x,
                'gap_end': evaluator_obj.gap_end_x,
                'platform_height': sim.platform_height,
                'deck_level': sim.deck_level,
                'max_budget': evaluator_obj.max_budget,
            }
        else:
            simulation_config = {
                'max_material_pixels': evaluator_obj.max_material_pixels,
                'boundary_buffer': 2,
                'reynolds_number': sim.Re,
            }
        return LLMAgent(
            simulation_type=sim_key,
            grid_shape=grid_shape,
            model=opt_params.get('model', 'claude-sonnet-4-6'),
            provider=opt_params.get('provider', 'anthropic'),
            base_url=opt_params.get('base_url'),
            reasoning_effort=opt_params.get('reasoning_effort'),
            simulation_config=simulation_config,
            metrics_fn=evaluator_obj.get_metrics,
            multi_objective=multi_objective,
            # objective_pair is only read in multi-objective mode, but keep it
            # coherent with the simulation even in single-objective mode.
            objective_pair=(objective_set if multi_objective
                            else ('lift_drag' if sim_key == 'wing' else 'load_cost')),
            include_hints=opt_params.get('include_hints', True),
            random_seed=opt_params.get('random_seed', None),
        )


def make_eval_callable(objective_set, evaluator_obj, opt_params):
    """Return the callable handed to optimizer.optimize().

    Single-objective objective sets pass the scalar evaluator directly; the three
    Pareto objective sets wrap it in the matching vector evaluator. The
    ``wind_reynolds`` default is 100.0 (the historical ``.get`` fallback), which
    is intentionally distinct from the UI slider default of 80.0.
    """
    if objective_set == 'load_cost':
        return BridgeLoadCostEvaluator(evaluator_obj).__call__
    elif objective_set == 'load_wind':
        return BridgeLoadWindEvaluator(
            evaluator_obj,
            reynolds=opt_params.get('wind_reynolds', 100.0),
            lbm_max_iter=opt_params.get('wind_lbm_max_iter', 2000),
        ).__call__
    elif objective_set == 'lift_drag':
        return WingLiftDragEvaluator(evaluator_obj).__call__
    else:
        return evaluator_obj.evaluate


def build_run_metadata(*, sim_type, grid_width, grid_height, sim_params,
                       opt_type, opt_params, max_generations, objective_set,
                       optimizer):
    """Assemble the run_metadata.json payload SnapshotManager persists.

    start_time/end_time/history are added later by SnapshotManager; this mirrors
    the dict the UI builds in launch_optimization. Only LLMAgent exposes
    get_run_config(), so the generation_config block is LLM-only.
    """
    metadata = {
        'sim_type': sim_type,
        'grid': [grid_width, grid_height],
        'opt_type': opt_type,
        'opt_params': {k: v for k, v in opt_params.items()
                       if k != 'random_seed' or v is not None},
        'sim_params': sim_params,
        'max_generations': max_generations,
        'objective_set': objective_set,
    }
    if hasattr(optimizer, 'get_run_config'):
        metadata['generation_config'] = optimizer.get_run_config()
    return metadata


# -- Background optimization worker (shared by the UI thread and the runner) --
def run_optimization_thread(optimizer, evaluator_fn, max_gen, stop_event, status, parallel):
    """Run optimize() to completion, reporting terminal state via ``status``.

    Does NOT touch st.session_state -- background threads in Streamlit 1.30+
    cannot safely read/write session state, and the headless runner has no
    session state at all. All communication goes through the ``status`` dict and
    ``stop_event``.

    Stop semantics:
      * Serial path -- the ``tracked_eval`` wrapper checks stop_event before
        every evaluation, so Stop takes effect within one eval (~ms-100ms).
      * Parallel path -- ``tracked_eval`` is a closure over stop_event and
        therefore not picklable, so workers receive the raw evaluator. Stop is
        checked between generations via ``optimizer.stop_check``.
    """
    try:
        if hasattr(optimizer, 'stop_check'):
            optimizer.stop_check = stop_event.is_set

        if parallel:
            optimizer.optimize(evaluator_fn, max_gen)
        else:
            def tracked_eval(pixels):
                if stop_event.is_set():
                    raise StopOptimization()
                return evaluator_fn(pixels)
            optimizer.optimize(tracked_eval, max_gen)

        status['state'] = 'done'
    except StopOptimization:
        status['state'] = 'stopped'
    except Exception as e:
        status['state'] = 'error'
        status['error'] = repr(e)
    finally:
        status['finished'] = True
