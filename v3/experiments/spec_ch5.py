"""Chapter 5 (Single-Objective Results) experiment matrix.

build_spec() returns one RunConfig per run, seeds/repeats already expanded. The
runner owns execution; this module owns WHAT to run and the budget arithmetic.
Chapter 6 is a sibling spec_ch6.py with the same RunConfig and the same runner.

Fairness: GA and SA are compared at a common evaluator-call budget B; the
analysis reports best-so-far at exactly B (see analysis/loader). GA hits B by
construction; SA is given min_temperature=0 and a generous iteration cap so it
always reaches >= B evaluator calls, with the true count recorded per run. The
LLM agent runs at a deliberately smaller iteration budget and is compared on the
cost axis (evaluations/tokens/wall-clock), not on equal evaluations.
"""

from runconfig import RunConfig

# --- Fixed experimental parameters (edit here to re-scope the whole matrix) ---
# Material budget differs by simulation. Wing optimizes fine at 0.1. The BRIDGE
# fraction is 0.05: at 0.12 the agent could still span the gap with a near-solid
# deck (a trivial optimum -- the Haiku pilot just filled the gap), so the budget is
# tightened to 0.05 to force a thinner, more material-efficient structure. NOTE:
# below ~0.10 the parametric GA gets fragile (some seeds collapse to 0.0 capacity),
# so expect a lower GA feasible-fraction at 0.05 -- a legitimate "restricted search
# is harder at a tight budget" signal to report, not a bug.
WING_MATERIAL_FRACTION = 0.1
BRIDGE_MATERIAL_FRACTION = 0.05
REYNOLDS = 100.0              # wing Reynolds number
WING_LBM_MAX_ITER = 8000      # wing LBM iteration cap; calibrated 2026-06-27 so the
                              # trailing-window time-averaged L/D is past the
                              # ~3500-iter transient (L/D settles by ~8000, <0.3%
                              # change to 14000; 5000 was inside the transient)
PRIMARY_GRID = (128, 64)      # full matrix resolution (width, height)
SCALING_GRIDS = [(256, 128), (512, 256)]  # section 5.6 reduced slice

# --- Budgets ---
B = 1480                      # common evaluator-call budget for GA & SA
GA_P = 30                     # GA population size


def ga_gens(budget, P=GA_P, elitism_fraction=0.05):
    """Generations so GA spends `budget` evaluator calls: P + G*(P - n_elite)."""
    n_elite = max(1, int(P * elitism_fraction))
    return (budget - P) // (P - n_elite)


GA_G = ga_gens(B)             # 50 -> 30 + 50*29 = 1480 exactly
SA_MAXGEN = B                 # SA runs to >= B evals (min_temperature=0); analysis truncates to B
LLM_ITERS = 40               # LLM iteration budget (small by design; cost-compared)
RANDOM_BUDGET = B             # random-search control: B independent parametric draws per seed

# GA/SA seeds. Bridge evaluations are cheap (~ms sparse solve), so the bridge runs
# 100 seeds for tight, well-resolved distributions; the wing LBM is ~1000x costlier
# per evaluation, so the wing stays at 10 seeds.
BRIDGE_SEEDS = range(100)
WING_SEEDS = range(10)
# RQ5 model list (unseedable; LISTED here, never hardcoded in the runner).
# Tuple = (provider, model, effort, primary_repeats). The 4th field is the number
# of repeats at the primary 128x64 grid (per sim): the two Claude models run 3,
# the gpt-oss configs 5. The resolution-scaling slice (Claude, bridge-only) is
# defined separately in build_spec.
MODELS = [
    ('anthropic', 'claude-haiku-4-5', None, 3),
    ('anthropic', 'claude-sonnet-4-6', None, 3),
    ('anthropic', 'claude-opus-4-8', None, 1),
    ('openai', 'openai/gpt-oss-120b', 'low', 5),
    ('openai', 'openai/gpt-oss-120b', 'high', 5),
    ('openai', 'openai/gpt-oss-20b', 'low', 5),
    ('openai', 'openai/gpt-oss-20b', 'high', 5),
]
# Prompt ablation (supervisor, p. 75: 'are these needed?'): the Sonnet bridge
# cohort re-run with the STRUCTURAL TIPS block removed from the system prompt.
# Same repeats, budget, and harness as the hinted Sonnet cohort; the difference in
# bridge quality is what the hints supply. LLM rows: --include-llm to run.
NO_HINTS_MODELS = [
    ('anthropic', 'claude-sonnet-4-6', None, 3),
]


def _mf(sim):
    """Per-simulation material fraction (bridge needs more budget than the wing)."""
    return BRIDGE_MATERIAL_FRACTION if sim == 'Bridge' else WING_MATERIAL_FRACTION


def _ga(sim, rep, grid, seed, gens):
    return RunConfig(sim, 'Genetic Algorithm', rep, 'single', grid,
                     max_generations=gens, budget_tag=f'P{GA_P}G{gens}',
                     seed=seed, population_size=GA_P,
                     max_material_fraction=_mf(sim),
                     reynolds_number=REYNOLDS, max_iterations=WING_LBM_MAX_ITER)


def _sa(sim, rep, grid, seed, maxgen=SA_MAXGEN):
    return RunConfig(sim, 'Simulated Annealing', rep, 'single', grid,
                     max_generations=maxgen, budget_tag=f'B{maxgen}',
                     seed=seed, min_temperature=0.0,
                     max_material_fraction=_mf(sim),
                     reynolds_number=REYNOLDS, max_iterations=WING_LBM_MAX_ITER)


def _llm(sim, grid, repeat, provider, model, effort, iters, hints=True):
    # include_hints is result-affecting and not part of the run-id key, so it is
    # folded into budget_tag (the documented contract in runconfig.run_id).
    return RunConfig(sim, 'LLM Agent', 'guided', 'single', grid,
                     max_generations=iters,
                     budget_tag=f'I{iters}' + ('' if hints else '-nohints'),
                     repeat=repeat, provider=provider, model=model,
                     reasoning_effort=effort, include_hints=hints,
                     max_material_fraction=_mf(sim),
                     reynolds_number=REYNOLDS, max_iterations=WING_LBM_MAX_ITER)


def _random(sim, grid, seed, budget=RANDOM_BUDGET):
    # Random-search control (supervisor, p. 96: 'How does random perform on the
    # parameterized design?'): `budget` independent draws from the parametric
    # initializer the GA and SA share, best kept; same seeds, same evaluator.
    return RunConfig(sim, 'Random Search', 'parametric', 'single', grid,
                     max_generations=budget, budget_tag=f'B{budget}',
                     seed=seed, max_material_fraction=_mf(sim),
                     reynolds_number=REYNOLDS, max_iterations=WING_LBM_MAX_ITER)


def build_spec():
    rows = []

    # Full matrix at the primary grid: GA/SA x {pixel, parametric} x seeds;
    # LLM x 6 model-configs x per-model repeats (Claude 3, gpt-oss 5; see MODELS).
    for sim in ('Bridge', 'Wing'):
        for rep in ('pixel', 'parametric'):
            for s in (BRIDGE_SEEDS if sim == 'Bridge' else WING_SEEDS):
                rows.append(_ga(sim, rep, PRIMARY_GRID, s, GA_G))
                rows.append(_sa(sim, rep, PRIMARY_GRID, s))
        for s in (BRIDGE_SEEDS if sim == 'Bridge' else WING_SEEDS):
            rows.append(_random(sim, PRIMARY_GRID, s))
        for (prov, model, eff, nrep) in MODELS:
            for r in range(nrep):
                rows.append(_llm(sim, PRIMARY_GRID, r, prov, model, eff, LLM_ITERS))
    for (prov, model, eff, nrep) in NO_HINTS_MODELS:
        for r in range(nrep):
            rows.append(_llm('Bridge', PRIMARY_GRID, r, prov, model, eff, LLM_ITERS, hints=False))

    # Reduced resolution-scaling slice (section 5.6): smaller budgets so wing LBM
    # stays affordable at higher resolutions. GA-parametric AND SA-parametric run
    # for both sims (3 seeds each); the LLM scaling point is the two Claude models
    # (sonnet-4-6 + haiku-4-5), BRIDGE-ONLY (3 repeats each). A wing design is
    # emitted as full grid row strings, so a 256x128/512x256 wing (~33k/131k chars)
    # overruns the 16000-token LLM output cap -> truncated JSON -> parse-fail
    # retries. The bridge emits compact "shapes" well under the cap.
    Bs = 300
    Gs = ga_gens(Bs)
    Is = 20
    for sim in ('Bridge', 'Wing'):
        for grid in SCALING_GRIDS:
            for s in range(3):
                rows.append(_ga(sim, 'parametric', grid, s, Gs))
                rows.append(_sa(sim, 'parametric', grid, s, Bs))
            if sim == 'Bridge':
                for model, nrep in (('claude-sonnet-4-6', 3), ('claude-haiku-4-5', 3),
                                    ('claude-opus-4-8', 1)):
                    for r in range(nrep):
                        rows.append(_llm(sim, grid, r, 'anthropic', model, None, Is))

    return rows
