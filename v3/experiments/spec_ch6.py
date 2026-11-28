"""Chapter 6 (Multi-Objective / Pareto Results) experiment matrix.

Sibling of ``spec_ch5.py``: the SAME RunConfig + runner + factory, but each run
optimizes a 2-objective pair and is judged by Pareto-front quality (hypervolume,
front size), not a scalar best-so-far. Three pairs:

  - ``load_cost``  (Bridge): (load capacity, -material cost)      -- cheap (ms sparse solve)
  - ``load_wind``  (Bridge): (load capacity, wind-safety margin)  -- a cross-sim LBM per eval
  - ``lift_drag``  (Wing):   (lift, -drag)                        -- one LBM per eval

Fairness. GA and SA share a common evaluator-call budget ``B`` PER PAIR. Under
NSGA-II the GA evaluates the FULL population every generation, so its eval count
is ``P*(G+1)`` (not Chapter 5's single-objective ``P + G*(P-n_elite)``); the GA
generations are chosen so ``P*(G+1) = B`` exactly. SA (AMOSA) runs with
``min_temperature=0`` and a cap of ``B`` iterations; the analysis scores each
run's final Pareto archive (unlike Chapter 5's truncate-to-B best-so-far axis).
The LLM agent runs a small fixed iteration budget and is compared
on the COST axis (evaluations / tokens / USD / wall-clock), as in Chapter 5.

Tiering (a deliberate cost decision; bridge seed counts raised to 100 on
2026-07-06). Both BRIDGE pairs run 100 seeds each: ``load_cost`` because it is a
millisecond bridge solve (larger budget B=1500), and ``load_wind`` because its
parametric feasibility is sparse at the 0.05 material fraction (a full cross-sim
LBM per eval, B=600) -- 100 seeds accumulate enough feasible designs for Pareto
statistics rather than the 1-5 the earlier 10-seed run produced. The WING pair
``lift_drag`` keeps a reduced 10 seeds (one LBM per eval, B=600), mirroring
Chapter 5's expensive-wing budget.

Scope. Primary grid 128x64 ONLY -- multi-objective resolution scaling, especially
the cross-sim pair, is left out of Chapter 6 by design.

Notes for the analysis/cost side (not this file):
  - ``load_wind`` per-eval cost (bridge static + cross-sim LBM) is NOT yet in
    ``per_eval_seconds.json``; it needs one ``calibrate.py`` entry. ``load_cost``
    ~ bridge-single, ``lift_drag`` ~ wing-single.
  - On ``lift_drag`` (Wing) the gpt-oss full-grid rendering failure from Chapter 5
    (the open models render ~0 valid wings) is treated as an established finding
    rather than re-demonstrated: the WING pair runs the Claude models ONLY (see
    ``build_spec``), so it carries no gpt-oss rows. The two BRIDGE pairs keep the
    full open-vs-proprietary roster. The Chapter-6 writeup should cite the
    Chapter-5 wing result for the open-model failure, not expect it in the Ch6
    ``lift_drag`` cohorts.
"""

from runconfig import RunConfig

# --- Fixed experimental parameters (edit here to re-scope the whole matrix) ---
BRIDGE_MATERIAL_FRACTION = 0.05   # bridge pairs (load_cost, load_wind)
WING_MATERIAL_FRACTION = 0.1      # wing pair (lift_drag)
REYNOLDS = 100.0                  # wing (lift_drag) LBM Reynolds number
WING_LBM_MAX_ITER = 8000          # wing (lift_drag) LBM iteration cap (as in Ch5)
WIND_REYNOLDS = 100.0             # load_wind cross-sim Reynolds number
WIND_LBM_MAX_ITER = 2000          # load_wind cross-sim LBM cap, PER evaluation
PRIMARY_GRID = (128, 64)          # the only grid in Chapter 6 (width, height)

GA_P = 30                         # GA population size (NSGA-II)
LLM_ITERS = 40                    # LLM iteration budget (small; cost-compared)

# --- The three Pareto pairs: (objective, simulation, budget B, GA/SA seeds) ---
PAIRS = [
    # objective,   sim,       B,    seeds
    ('load_cost',  'Bridge', 1500, range(100)),  # cheap ms bridge solve -> 100 seeds
    ('load_wind',  'Bridge',  600, range(100)),  # sparse feasibility -> 100 seeds for enough feasible samples
    ('lift_drag',  'Wing',    600, range(10)),   # one LBM per eval -> reduced
]

# RQ6 model roster (unseedable; LISTED here, never hardcoded in the runner).
# (provider, model, effort, repeats) -- the two Claude workhorses run 3, opus a
# single reference run, each gpt-oss config 3 (reduced from Chapter 5's 5 to trim
# the sweep; the Claude repeats still match Ch5). Applied per pair, except the wing
# pair (lift_drag) runs the Claude rows only -- see build_spec.
MODELS = [
    ('anthropic', 'claude-haiku-4-5', None, 3),
    ('anthropic', 'claude-sonnet-4-6', None, 3),
    ('anthropic', 'claude-opus-4-8', None, 1),
    ('openai', 'openai/gpt-oss-120b', 'low', 3),
    ('openai', 'openai/gpt-oss-120b', 'high', 3),
    ('openai', 'openai/gpt-oss-20b', 'low', 3),
    ('openai', 'openai/gpt-oss-20b', 'high', 3),
]


def ga_gens(budget, P=GA_P):
    """Generations so an NSGA-II GA spends exactly `budget` evaluator calls.

    NSGA-II evaluates a full population of P offspring every generation plus the
    initial population, so the eval count is P*(G+1). Solving for G:
    """
    return budget // P - 1


def _mf(sim):
    return BRIDGE_MATERIAL_FRACTION if sim == 'Bridge' else WING_MATERIAL_FRACTION


def _shared(objective, sim):
    """Optimizer-agnostic fields for a pair. reynolds_number/max_iterations are
    only consumed by the wing sim_params (ignored for the bridge pairs); the
    wind_* fields are only read by the load_wind cross-sim evaluator."""
    kw = dict(max_material_fraction=_mf(sim),
              reynolds_number=REYNOLDS, max_iterations=WING_LBM_MAX_ITER)
    if objective == 'load_wind':
        kw.update(wind_reynolds=WIND_REYNOLDS, wind_lbm_max_iter=WIND_LBM_MAX_ITER)
    return kw


def _ga(objective, sim, rep, seed, gens):
    return RunConfig(sim, 'Genetic Algorithm', rep, objective, PRIMARY_GRID,
                     max_generations=gens, budget_tag=f'P{GA_P}G{gens}',
                     seed=seed, population_size=GA_P, **_shared(objective, sim))


def _sa(objective, sim, rep, seed, maxgen):
    return RunConfig(sim, 'Simulated Annealing', rep, objective, PRIMARY_GRID,
                     max_generations=maxgen, budget_tag=f'B{maxgen}',
                     seed=seed, min_temperature=0.0, **_shared(objective, sim))


def _llm(objective, sim, repeat, provider, model, effort, iters):
    return RunConfig(sim, 'LLM Agent', 'guided', objective, PRIMARY_GRID,
                     max_generations=iters, budget_tag=f'I{iters}',
                     repeat=repeat, provider=provider, model=model,
                     reasoning_effort=effort, **_shared(objective, sim))


def build_spec():
    rows = []
    for objective, sim, budget, seeds in PAIRS:
        gens = ga_gens(budget)                      # NSGA-II: P*(gens+1) = budget
        for rep in ('pixel', 'parametric'):
            for s in seeds:
                rows.append(_ga(objective, sim, rep, s, gens))
                rows.append(_sa(objective, sim, rep, s, budget))
        # gpt-oss cannot render the full-grid wing (Chapter 5: ~0 valid designs),
        # so the WING pair runs the Claude models only; the bridge pairs keep the
        # full open-vs-proprietary roster.
        models = ([m for m in MODELS if m[0] == 'anthropic']
                  if objective == 'lift_drag' else MODELS)
        for (prov, model, eff, nrep) in models:
            for r in range(nrep):
                rows.append(_llm(objective, sim, r, prov, model, eff, LLM_ITERS))
    return rows
