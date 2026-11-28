"""Headless batch runner for the thesis experiment matrix.

Materializes a spec (a list of RunConfig) into Run-Browser-compatible runs/
artifacts, idempotently and resumably. Reuses the exact factory + snapshot +
optimize-thread code the Streamlit UI uses, so batch runs are indistinguishable
from UI runs on disk.

LLM rows call the provider API and are SKIPPED by default; pass --include-llm to
run them (set ANTHROPIC_API_KEY / OPENROUTER_API_KEY first). GA/SA rows are
API-free.

Usage:
    python run_experiments.py --spec spec_ch5            # GA/SA only (API-free)
    python run_experiments.py --spec spec_ch5 --list     # print the plan, run nothing
    python run_experiments.py --spec spec_ch5 --include-llm   # also run LLM rows (calls APIs)
    python run_experiments.py --spec spec_ch5 --only wing_ga  # filter by run-id substring
"""

import os
# Pin BLAS to one thread per process BEFORE importing numpy, so a GA n_workers>1
# run does not oversubscribe (mirrors ui/app.py). setdefault respects overrides.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import sys
import json
import shutil
import argparse
import importlib
import threading
import concurrent.futures as cf
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # snapshots.render_thumbnail uses pyplot; avoid a GUI backend

# Path setup (same pattern as the demos and the UI).
script_dir = os.path.dirname(os.path.abspath(__file__))
v3_dir = os.path.dirname(script_dir)
main_dir = os.path.join(v3_dir, 'src', 'main')
sys.path.insert(0, main_dir)
sys.path.insert(0, script_dir)  # so spec modules + runconfig import as top-level

from experiment_factory import (create_evaluator, create_optimizer,
                                 make_eval_callable, build_run_metadata,
                                 run_optimization_thread)
from ui.snapshots import SnapshotManager
from runconfig import EvalCounter

DEFAULT_RUNS_DIR = os.path.join(v3_dir, 'runs')


_MULTI_OBJECTIVES = ('load_cost', 'load_wind', 'lift_drag')


def _final_eval_count(counter, cfg):
    """True evaluator-call count. The serial counter is exact; for a parallel GA
    (the counter lived in worker copies, so the main count is 0) fall back to the
    deterministic GA eval count. Single-objective GA skips the elites each
    generation; multi-objective GA (NSGA-II) evaluates a full P offspring with no
    elite skip, so the two formulas differ."""
    if counter.count > 0:
        return counter.count
    if cfg.optimizer == 'Genetic Algorithm' and cfg.population_size:
        P, G = cfg.population_size, cfg.max_generations
        if cfg.objective in _MULTI_OBJECTIVES:
            return P * (G + 1)
        n_elite = max(1, int(P * 0.05))
        return P + G * (P - n_elite)
    return counter.count


def _poll_snapshot(sm, optimizer, evaluator_obj, sim_label):
    """maybe_snapshot, guarded against an empty history (before generation 0)."""
    if optimizer.get_history():
        sm.maybe_snapshot(optimizer, evaluator_obj, sim_label)


def run_one(cfg, runs_dir, snapshot_interval, force_n_workers=None):
    """Execute one RunConfig, writing Run-Browser-compatible artifacts.

    Returns 'skip' (already complete), 'done', 'stopped', or 'error'. An
    interrupted/partial run is left without an end_time so the next invocation
    re-runs it; a finished run is finalized (and, for any multi-objective
    objective, gets final_pareto.npz via the optimizer's multi_objective flag).

    force_n_workers overrides the config's GA worker count; the run-level parallel
    path passes 1 so a pooled run never spawns a nested process pool.
    """
    run_dir = Path(runs_dir) / cfg.run_id()
    meta_path = run_dir / 'run_metadata.json'
    if run_dir.exists():
        existing = None
        if meta_path.exists():
            try:
                existing = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                existing = None
        if existing is not None and 'end_time' in existing:
            return 'skip'
        # Incomplete (no end_time), malformed, or missing metadata (e.g. a crash
        # between mkdir and the first metadata write) -> optimize() can't resume
        # mid-run, so wipe and re-run cleanly to avoid stale gen_* snapshots.
        shutil.rmtree(run_dir, ignore_errors=True)

    gw, gh = cfg.grid
    grid_shape = (gh, gw)  # (height, width), matching app.py
    sim_params = cfg.sim_params()
    opt_params = cfg.opt_params()
    if force_n_workers is not None and 'n_workers' in opt_params:
        opt_params['n_workers'] = force_n_workers

    evaluator_obj = create_evaluator(cfg.sim, gw, gh, sim_params)
    optimizer = create_optimizer(cfg.optimizer, cfg.sim, grid_shape, opt_params, evaluator_obj)
    eval_callable = make_eval_callable(cfg.objective, evaluator_obj, opt_params)

    parallel = (opt_params.get('n_workers') or 1) > 1
    track_conv = (cfg.sim == 'Wing' and cfg.objective == 'single' and not parallel)
    counter = EvalCounter(eval_callable,
                          convergence_evaluator=evaluator_obj if track_conv else None)

    metadata = build_run_metadata(
        sim_type=cfg.sim, grid_width=gw, grid_height=gh, sim_params=sim_params,
        opt_type=cfg.optimizer, opt_params=opt_params,
        max_generations=cfg.max_generations, objective_set=cfg.objective,
        optimizer=optimizer)
    metadata['experiment'] = cfg.factors()
    # LLM runs are expensive and short (tens of iterations) -> snapshot EVERY
    # iteration to keep the full trajectory; GA/SA (hundreds/thousands of cheap,
    # reproducible generations) keep the coarser interval.
    interval = 1 if cfg.is_llm() else snapshot_interval
    sm = SnapshotManager(run_dir, interval, metadata)

    stop_event = threading.Event()
    status = {'finished': False, 'state': 'running', 'error': None}
    thread = threading.Thread(
        target=run_optimization_thread,
        args=(optimizer, counter, cfg.max_generations, stop_event, status, parallel),
        daemon=True,
    )
    thread.start()
    try:
        while not status['finished']:
            thread.join(timeout=2.0)
            _poll_snapshot(sm, optimizer, evaluator_obj, cfg.sim)
    except KeyboardInterrupt:
        stop_event.set()
        thread.join()
        _poll_snapshot(sm, optimizer, evaluator_obj, cfg.sim)
        # Leave the run without end_time so it re-runs next launch.
        raise

    _poll_snapshot(sm, optimizer, evaluator_obj, cfg.sim)
    if status['state'] == 'done':
        # SnapshotManager copies metadata at init, so post-run fields must be set
        # on sm.metadata (what finalize persists), not the local dict.
        sm.metadata['n_evaluations'] = _final_eval_count(counter, cfg)
        if track_conv:
            sm.metadata['wing_valid_evals'] = counter.wing_valid
            sm.metadata['wing_stationary_evals'] = counter.wing_stationary
        sol = getattr(optimizer, 'best_solution', None)
        if sol is not None:
            np.save(run_dir / 'final_design.npy', np.asarray(sol))
        sm.finalize(optimizer.get_history(), optimizer=optimizer)
        # LLM runs: persist the full reasoning transcript (prompts + raw responses
        # + chain-of-thought) alongside the run, kept out of run_metadata.json.
        if cfg.is_llm() and hasattr(optimizer, 'write_conversation'):
            optimizer.write_conversation(run_dir / 'conversation.json')
    return status['state']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--spec', default='spec_ch5', help='spec module exposing build_spec()')
    ap.add_argument('--runs-dir', default=DEFAULT_RUNS_DIR)
    ap.add_argument('--snapshot-interval', type=int, default=5)
    ap.add_argument('--only', default=None, help='substring filter on run-id')
    ap.add_argument('--include-llm', action='store_true',
                    help='also run LLM rows (these CALL the provider API; off by default)')
    ap.add_argument('--list', action='store_true', help='print the plan and exit')
    ap.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1),
                    help='concurrent runs (run-level parallelism). Default 8 -- the '
                         'measured throughput sweet spot for these memory-bandwidth-'
                         'bound LBM/solver workloads; MORE cores do not help and '
                         '>~8 is slower. Each run uses ~1 core (GA n_workers forced '
                         'to 1). Use --jobs 1 for a clean serial wall-clock measurement.')
    args = ap.parse_args()

    spec_mod = importlib.import_module(args.spec)
    configs = spec_mod.build_spec()
    if args.only:
        configs = [c for c in configs if args.only in c.run_id()]

    runnable, skipped_llm = [], 0
    for c in configs:
        if c.is_llm() and not args.include_llm:
            skipped_llm += 1
            continue
        runnable.append(c)

    if args.list:
        for c in runnable:
            print(c.run_id())
        print(f"\n[plan] {len(runnable)} runnable; {skipped_llm} LLM rows skipped "
              f"(set API key + pass --include-llm to run them).")
        return

    jobs = max(1, args.jobs)
    print(f"[runner] spec={args.spec} runnable={len(runnable)} "
          f"llm_skipped={skipped_llm} jobs={jobs} runs_dir={args.runs_dir}")
    tally = {'done': 0, 'skip': 0, 'stopped': 0, 'error': 0}
    n = len(runnable)

    if jobs == 1:
        for i, c in enumerate(runnable, 1):
            print(f"[{i}/{n}] {c.run_id()} ...", flush=True)
            state = run_one(c, args.runs_dir, args.snapshot_interval)
            tally[state] = tally.get(state, 0) + 1
            print(f"    -> {state}", flush=True)
    else:
        # Run-level parallelism: up to `jobs` independent runs at once, each on
        # ~1 core (GA workers forced to 1 to avoid nested process pools). Runs write
        # to distinct run dirs and are seeded, so results are identical to serial.
        done = 0
        with cf.ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(run_one, c, args.runs_dir, args.snapshot_interval, 1): c
                    for c in runnable}
            try:
                for fut in cf.as_completed(futs):
                    c = futs[fut]
                    try:
                        state = fut.result()
                    except cf.BrokenExecutor:
                        # A worker died hard (e.g. OOM/segfault) and the pool is
                        # dead. Remaining runs are left un-attempted and resume on
                        # the next launch (completed runs skip), so don't mislabel
                        # them all as 'error'.
                        print("[runner] a worker process died (broken pool); "
                              "remaining runs NOT attempted -- re-run to resume.",
                              flush=True)
                        break
                    except Exception as e:  # a normal per-run exception
                        state = 'error'
                        print(f"    {c.run_id()} worker error: {e!r}", flush=True)
                    done += 1
                    tally[state] = tally.get(state, 0) + 1
                    print(f"[{done}/{n}] {c.run_id()} -> {state}", flush=True)
            except KeyboardInterrupt:
                print("[runner] interrupted; cancelling pending runs (in-flight runs "
                      "are left without end_time and re-run next launch).", flush=True)
                ex.shutdown(cancel_futures=True)
                raise

    print(f"[runner] done={tally['done']} skip(already complete)={tally['skip']} "
          f"stopped={tally['stopped']} error={tally['error']}")
    if skipped_llm:
        print(f"[runner] {skipped_llm} LLM rows were NOT run. To run them yourself: "
              f"set ANTHROPIC_API_KEY / OPENROUTER_API_KEY and re-run with --include-llm.")


if __name__ == '__main__':
    main()
