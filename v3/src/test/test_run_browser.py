"""
Tests for the run browser's list_runs helper.

Validates skipping of empty/malformed run directories, graceful handling of
incomplete runs (no end_time), and extraction of objective_set, pareto_size,
and the incomplete flag from run metadata.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'main'))

from ui.snapshots import list_runs, load_final_pareto


def _write_run(parent: Path, timestamp: str, *, complete: bool = True,
               objective_set: str = 'single', sim_type: str = 'Bridge',
               opt_type: str = 'Genetic Algorithm', grid=(64, 32),
               generations: int = 5, max_generations: int = 20):
    d = parent / timestamp
    d.mkdir(parents=True)
    history = [{'generation': i, 'best_fitness': float(i)} for i in range(generations)]
    if objective_set != 'single':
        for h in history:
            h['pareto_size'] = h['generation'] + 1
            h['hypervolume_2d'] = float(h['generation']) * 0.1
            h['pareto_front'] = []
    meta = {
        'sim_type': sim_type,
        'grid': list(grid),
        'opt_type': opt_type,
        'opt_params': {},
        'sim_params': {},
        'max_generations': max_generations,
        'objective_set': objective_set,
        'start_time': '2026-04-30T00:00:00',
        'history': history,
    }
    if complete:
        meta['end_time'] = '2026-04-30T00:01:00'
    (d / 'run_metadata.json').write_text(json.dumps(meta))
    return d


def test_returns_empty_for_missing_dir():
    with tempfile.TemporaryDirectory() as tmp:
        runs = list_runs(Path(tmp) / 'nope')
        assert runs == []


def test_returns_empty_for_empty_dir():
    with tempfile.TemporaryDirectory() as tmp:
        assert list_runs(Path(tmp)) == []


def test_skips_dirs_without_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'no_meta').mkdir()
        _write_run(Path(tmp), '20260101_000000')
        runs = list_runs(Path(tmp))
        assert len(runs) == 1
        assert runs[0]['timestamp'] == '20260101_000000'


def test_skips_malformed_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / '20260101_111111'
        bad.mkdir()
        (bad / 'run_metadata.json').write_text('not json')
        _write_run(Path(tmp), '20260101_222222')
        runs = list_runs(Path(tmp))
        assert len(runs) == 1
        assert runs[0]['timestamp'] == '20260101_222222'


def test_sorted_descending_by_timestamp():
    with tempfile.TemporaryDirectory() as tmp:
        _write_run(Path(tmp), '20260101_000000')
        _write_run(Path(tmp), '20260201_000000')
        _write_run(Path(tmp), '20260301_000000')
        runs = list_runs(Path(tmp))
        assert [r['timestamp'] for r in runs] == [
            '20260301_000000', '20260201_000000', '20260101_000000']


def test_incomplete_flag():
    with tempfile.TemporaryDirectory() as tmp:
        _write_run(Path(tmp), '20260101_000000', complete=True)
        _write_run(Path(tmp), '20260201_000000', complete=False)
        runs = list_runs(Path(tmp))
        by_ts = {r['timestamp']: r for r in runs}
        assert by_ts['20260201_000000']['incomplete'] is True
        assert by_ts['20260101_000000']['incomplete'] is False


def test_objective_set_extracted():
    with tempfile.TemporaryDirectory() as tmp:
        _write_run(Path(tmp), '20260101_000000', objective_set='load_cost')
        _write_run(Path(tmp), '20260201_000000', objective_set='single')
        runs = list_runs(Path(tmp))
        objs = sorted(r['objective_set'] for r in runs)
        assert objs == ['load_cost', 'single']


def test_pareto_size_only_for_multi_objective():
    with tempfile.TemporaryDirectory() as tmp:
        _write_run(Path(tmp), '20260101_000000', objective_set='single')
        _write_run(Path(tmp), '20260201_000000', objective_set='load_cost')
        runs = list_runs(Path(tmp))
        for r in runs:
            if r['objective_set'] == 'single':
                assert r['pareto_size'] is None
            else:
                assert r['pareto_size'] is not None


def test_load_final_pareto_missing_returns_none():
    with tempfile.TemporaryDirectory() as tmp:
        assert load_final_pareto(Path(tmp)) is None


def test_load_final_pareto_malformed_returns_none():
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / 'final_pareto.npz').write_text('not a npz')
        assert load_final_pareto(Path(tmp)) is None


def test_load_final_pareto_roundtrip_upcasts_to_int32():
    """Designs are stored as int8 to save space but loaded as int32 to match
    the dtype the optimizers produce -- prevents downstream dtype surprises."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        designs_i8 = np.array([[[0, 1], [1, 2]], [[2, 2], [1, 0]]], dtype=np.int8)
        objs = np.array([[1.0, -2.0], [3.0, -1.0]])
        np.savez_compressed(d / 'final_pareto.npz',
                            designs=designs_i8, objectives=objs)
        loaded = load_final_pareto(d)
        assert loaded is not None
        ld, lo = loaded
        assert ld.dtype == np.int32
        assert lo.dtype == np.float64
        np.testing.assert_array_equal(ld, designs_i8.astype(np.int32))
        np.testing.assert_array_equal(lo, objs)
