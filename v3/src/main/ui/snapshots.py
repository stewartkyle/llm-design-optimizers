"""
Snapshot management for optimization runs.

Writes periodic design snapshots (pixel arrays + rendered thumbnails) to
v3/runs/<timestamp>/ during an optimization so long runs can be monitored and
replayed after the fact.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

def render_thumbnail(solution: np.ndarray, sim_label: str, evaluator_obj: Any) -> Figure:
    """Render a lightweight structure-only thumbnail.

    No simulation evaluation -- just the pixels and (for bridge) the fixed
    platform geometry overlay so you can orient the design visually.
    """
    fig, ax = plt.subplots(figsize=(3, 2), dpi=80)

    if sim_label == 'Bridge':
        sim = evaluator_obj.simulation
        vis = np.full((sim.grid_height, sim.grid_width, 3), 0.95)
        vis[:sim.platform_height, :sim.gap_start_x] = [0.4, 0.4, 0.4]
        vis[:sim.platform_height, sim.gap_end_x:] = [0.4, 0.4, 0.4]
        vis[0:1, sim.gap_start_x:sim.gap_end_x] = [0.6, 0.5, 0.4]
        vis[solution == 1] = [0.2, 0.4, 0.8]
        vis[solution == 2] = [0.8, 0.2, 0.2]
        ax.imshow(vis, origin='lower', aspect='equal')
        ax.axhline(y=sim.deck_level, color='green', linestyle='--', alpha=0.3)
    else:
        ax.imshow(solution, cmap='binary', origin='lower', aspect='equal')

    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout(pad=0.2)
    return fig


class SnapshotManager:
    """Captures snapshots of the current best design every N generations.

    Snapshots are written to run_dir/gen_<N>/{design.npy, thumbnail.png}, and
    run_dir/run_metadata.json is refreshed on every snapshot so crashed runs
    still have trajectory metadata on disk.
    """

    def __init__(self, run_dir: Path, interval: int, metadata: dict):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.interval = max(1, int(interval))
        self.metadata = dict(metadata)
        self.metadata.setdefault('start_time', datetime.now().isoformat())
        self.last_snapshot_gen = 0
        self._write_metadata()

    def maybe_snapshot(self, optimizer: Any, evaluator_obj: Any, sim_label: str) -> bool:
        """Snapshot if the optimizer has advanced by at least `interval` generations.

        Returns True if a snapshot was written.
        """
        if optimizer is None or optimizer.best_solution is None:
            return False

        history = optimizer.get_history()
        if not history:
            return False
        current_gen = int(history[-1].get('generation', len(history)))
        if current_gen < self.last_snapshot_gen + self.interval:
            return False

        solution = optimizer.best_solution.copy()
        fitness = float(optimizer.best_fitness)

        gen_dir = self.run_dir / f'gen_{current_gen:06d}'
        gen_dir.mkdir(parents=True, exist_ok=True)
        np.save(gen_dir / 'design.npy', solution)

        fig = render_thumbnail(solution, sim_label, evaluator_obj)
        fig.savefig(gen_dir / 'thumbnail.png', bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

        (gen_dir / 'snapshot.json').write_text(json.dumps({
            'generation': current_gen,
            'best_fitness': fitness,
            'timestamp': datetime.now().isoformat(),
        }, indent=2))

        self.last_snapshot_gen = current_gen
        self.metadata['history'] = history
        self._write_metadata()
        return True

    def finalize(self, final_history: list, end_time: datetime | None = None,
                 optimizer: Any = None) -> None:
        self.metadata['end_time'] = (end_time or datetime.now()).isoformat()
        self.metadata['history'] = final_history
        self._write_metadata()

        if optimizer is not None and getattr(optimizer, 'multi_objective', False):
            front = optimizer.get_pareto_front()
            if front:
                # Best-effort: any structural issue (mixed shapes, non-array
                # entries) or a disk failure should not crash result rendering,
                # since run_metadata.json is already written.
                try:
                    designs = np.stack([d.astype(np.int8) for d, _ in front])
                    objectives = np.stack([np.asarray(o, dtype=np.float64)
                                            for _, o in front])
                    np.savez_compressed(
                        self.run_dir / 'final_pareto.npz',
                        designs=designs,
                        objectives=objectives,
                    )
                except (OSError, ValueError, TypeError):
                    pass

    def _write_metadata(self) -> None:
        path = self.run_dir / 'run_metadata.json'
        path.write_text(json.dumps(self.metadata, indent=2, default=_json_default))


def list_runs(runs_dir: Path) -> list:
    """List all runs in a runs directory, newest first.

    Returns a list of dicts with keys: path, timestamp, sim_type, opt_type,
    grid (tuple), generations (int), final_fitness (float), objective_set (str),
    pareto_size (int or None), incomplete (bool, True if no end_time).

    Directories without a parseable run_metadata.json are skipped silently.
    """
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return []

    rows = []
    for d in runs_dir.iterdir():
        if not d.is_dir():
            continue
        meta_path = d / 'run_metadata.json'
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue

        history = meta.get('history') or []
        last_record = history[-1] if history else {}
        objective_set = meta.get('objective_set', 'single')

        rows.append({
            'path': d,
            'timestamp': d.name,
            'sim_type': meta.get('sim_type', 'Unknown'),
            'opt_type': meta.get('opt_type', 'Unknown'),
            'grid': tuple(meta.get('grid', [0, 0])),
            'generations': len(history),
            'final_fitness': float(last_record.get('best_fitness', 0.0)),
            'objective_set': objective_set,
            'pareto_size': last_record.get('pareto_size') if objective_set != 'single' else None,
            'incomplete': 'end_time' not in meta,
            'metadata': meta,
        })

    rows.sort(key=lambda r: r['timestamp'], reverse=True)
    return rows


def load_final_pareto(run_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load the final Pareto archive saved by SnapshotManager.finalize.

    Returns (designs, objectives) where designs has shape (N, H, W) with dtype
    int32 (upcast from on-disk int8 to match the dtype produced by the
    optimizers, so callers can mix loaded archive entries with fresh ones
    without dtype surprises). Objectives has shape (N, 2). Returns None if
    the file is missing or malformed -- older runs won't have it.
    """
    p = Path(run_dir) / 'final_pareto.npz'
    if not p.exists():
        return None
    try:
        with np.load(p) as data:
            return (data['designs'].astype(np.int32, copy=True),
                    data['objectives'].astype(np.float64, copy=True))
    except (OSError, KeyError, ValueError):
        return None


def list_snapshots(run_dir: Path) -> list:
    """Return sorted list of {generation, fitness, design_path, png_path}."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return []

    entries = []
    for gen_dir in sorted(run_dir.glob('gen_*')):
        png = gen_dir / 'thumbnail.png'
        design = gen_dir / 'design.npy'
        meta = gen_dir / 'snapshot.json'
        if not (png.exists() and design.exists()):
            continue
        info: dict[str, Any] = {'png_path': png, 'design_path': design}
        # Tolerate missing or malformed snapshot.json the same way list_runs
        # tolerates missing/malformed run_metadata.json: fall back to deriving
        # generation from the directory name and use 0.0 for fitness.
        gen_from_name = int(gen_dir.name.split('_')[1])
        if meta.exists():
            try:
                data = json.loads(meta.read_text())
                info['generation'] = data.get('generation', gen_from_name)
                info['fitness'] = data.get('best_fitness', 0.0)
            except (json.JSONDecodeError, OSError):
                info['generation'] = gen_from_name
                info['fitness'] = 0.0
        else:
            info['generation'] = gen_from_name
            info['fitness'] = 0.0
        entries.append(info)

    entries.sort(key=lambda e: e['generation'])
    return entries


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj
