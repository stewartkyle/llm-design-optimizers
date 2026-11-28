"""Experiment configuration record shared by the spec modules and the runner.

A RunConfig is exactly one run (seeds/repeats already expanded). It knows how to
turn itself into the sim_params / opt_params dicts the shared factory consumes, a
collision-free run-id (the resumability key), and the factor dict the analysis
groups by. The same RunConfig serves Chapter 5 (single-objective) and Chapter 6
(the three Pareto pairs) -- only the spec rows differ.
"""

import re
from dataclasses import dataclass, field


_OPT_TAG = {
    'Genetic Algorithm': 'ga',
    'Simulated Annealing': 'sa',
    'LLM Agent': 'llm',
    'Random Search': 'random',
}
_REP_TAG = {'pixel': 'pixel', 'parametric': 'param', 'guided': 'guided'}


def _sanitize_model(model):
    """Filesystem-safe model basename ('openai/gpt-oss-120b' -> 'gpt-oss-120b')."""
    if not model:
        return '-'
    base = model.split('/')[-1]
    return re.sub(r'[^A-Za-z0-9._-]', '-', base)


@dataclass(frozen=True)
class RunConfig:
    sim: str                      # 'Bridge' | 'Wing'
    optimizer: str                # 'Genetic Algorithm' | 'Simulated Annealing' | 'LLM Agent' | 'Random Search'
    representation: str           # 'pixel' | 'parametric' | 'guided' (LLM)
    objective: str                # 'single' | 'load_cost' | 'load_wind' | 'lift_drag'
    grid: tuple                   # (width, height)
    max_generations: int          # value passed to optimize(): GA->generations, SA->iterations, LLM->iterations
    budget_tag: str               # run-id budget field, e.g. 'P30G50' | 'B1480' | 'I40'
    seed: int = None              # GA/SA reproducibility; None for LLM
    repeat: int = None            # LLM repeat index; None for GA/SA
    population_size: int = None   # GA only
    mutation_rate: float = 0.05   # GA only
    cooling_rate: float = 0.97    # SA only
    min_temperature: float = 1e-6 # SA only; 0.0 in experiment runs so the floor never ends a run early
    n_workers: int = 1            # GA only; 1 keeps the eval counter and wall-clock comparable
    provider: str = None          # LLM
    model: str = None             # LLM (raw id, incl. 'openai/...')
    reasoning_effort: str = None  # LLM (gpt-oss only)
    include_hints: bool = True    # LLM; False drops the prompt's domain-hint block (fold into budget_tag)
    max_material_fraction: float = 0.3
    reynolds_number: float = 100.0    # wing only
    max_iterations: int = 8000        # wing LBM cap (calibrated 2026-06-27: the
                                      # time-averaged L/D settles by ~8000; 5000
                                      # is still inside the ~3500-iter transient)
    wind_reynolds: float = None       # load_wind only (Ch6)
    wind_lbm_max_iter: int = None     # load_wind only (Ch6)

    def is_llm(self):
        return self.optimizer == 'LLM Agent'

    def sim_params(self):
        sp = {'max_material_fraction': self.max_material_fraction}
        if self.sim == 'Wing':
            sp['reynolds_number'] = self.reynolds_number
            sp['max_iterations'] = self.max_iterations
        return sp

    def opt_params(self):
        """The dict create_optimizer + make_eval_callable read (mirrors the UI's opt_params)."""
        p = {'objective_set': self.objective, 'max_generations': self.max_generations}
        if self.optimizer == 'Genetic Algorithm':
            p['representation'] = self.representation
            p['population_size'] = self.population_size
            p['mutation_rate'] = self.mutation_rate
            p['n_workers'] = self.n_workers
            p['random_seed'] = self.seed
        elif self.optimizer == 'Simulated Annealing':
            p['representation'] = self.representation
            p['cooling_rate'] = self.cooling_rate
            p['min_temperature'] = self.min_temperature
            p['random_seed'] = self.seed
        elif self.optimizer == 'Random Search':
            p['representation'] = self.representation
            p['random_seed'] = self.seed
        else:  # LLM Agent
            p['provider'] = self.provider
            p['model'] = self.model
            p['reasoning_effort'] = self.reasoning_effort
            p['include_hints'] = self.include_hints
        if self.objective == 'load_wind':
            p['wind_reynolds'] = self.wind_reynolds
            p['wind_lbm_max_iter'] = self.wind_lbm_max_iter
        return p

    def factors(self):
        """Flat factor dict stored under metadata['experiment'] for analysis grouping."""
        return {
            'sim': self.sim,
            'optimizer': self.optimizer,
            'representation': self.representation,
            'objective': self.objective,
            'grid': list(self.grid),
            'budget_tag': self.budget_tag,
            'seed': self.seed,
            'repeat': self.repeat,
            'provider': self.provider,
            'model': self.model,
            'reasoning_effort': self.reasoning_effort,
            'include_hints': self.include_hints,
        }

    def run_id(self):
        """Deterministic, collision-free directory name (the resumability key).

        Encodes sim, optimizer, representation, objective, grid, provider+model,
        effort, budget, and replicate -- so two budgets, or a Ch5 'single' run
        and a Ch6 pair run, never share a directory.

        CONTRACT: any result-affecting factor NOT in this key (mutation_rate,
        cooling_rate, reynolds_number, wind_*, n_workers, ...) must be held fixed
        within a (sim, opt, rep, objective, grid, model, effort) cell, or folded
        into budget_tag. The Chapter-5 spec holds them fixed, so the key is
        collision-free there; a sensitivity study that varies one must extend
        budget_tag accordingly.
        """
        gw, gh = self.grid
        opt = _OPT_TAG[self.optimizer]
        rep = _REP_TAG[self.representation]
        model = _sanitize_model(self.model)
        if self.provider and self.model:
            # Disambiguate the same model basename across providers.
            model = f"{self.provider}-{model}"
        effort = self.reasoning_effort or '-'
        replicate = f's{self.seed:02d}' if self.seed is not None else f'r{self.repeat:02d}'
        return (f"{self.sim.lower()}_{opt}_{rep}_{self.objective}_"
                f"{gw}x{gh}_{model}_{effort}_{self.budget_tag}_{replicate}")


class EvalCounter:
    """Wrap an evaluator to count true evaluator calls and (serial wing
    single-objective only) tally LBM convergence.

    Defined at module scope so it pickles for the GA parallel path. Under
    parallelism each worker holds its own copy, so the main-process ``count``
    stays 0 -- the runner falls back to the GA formula for n_evals there, and
    convergence tallying is disabled (convergence_evaluator=None).
    """

    def __init__(self, base, convergence_evaluator=None):
        self.base = base
        self.convergence_evaluator = convergence_evaluator
        self.count = 0
        self.wing_valid = 0
        self.wing_stationary = 0

    def __call__(self, pixels):
        self.count += 1
        result = self.base(pixels)
        if self.convergence_evaluator is not None:
            m = self.convergence_evaluator.get_metrics()
            # Valid wings return detailed metrics (no 'valid' key); invalid ones
            # return {'valid': False, ...}. get_metrics is a cheap read of the
            # last evaluation -- it does not re-run the LBM. force_stationary flags
            # whether the time-averaged force is a trustworthy measurement.
            if m.get('valid', True) is not False:
                self.wing_valid += 1
                if m.get('force_stationary', m.get('converged')):
                    self.wing_stationary += 1
        return result
