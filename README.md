# Large Language Model Agents as Design Optimizers for Physics Simulations

Code for a Master of Science thesis in Modelling and Computational Science (Ontario Tech University, 2026).

The thesis compares a large language model (LLM) agent with a genetic algorithm and simulated annealing on two design problems built on a shared pixel grid. One is a wing in a two-dimensional lattice-Boltzmann flow, scored by its lift-to-drag ratio. The other is a bridge rated by a static lattice-spring solver under a travelling load, scored by its load capacity. The thesis also covers multi-objective Pareto search (bridge load against cost and against a coupled wind loading, wing lift against drag) and a random-search control.

The tag `thesis-final` marks the version that produced every result in the thesis. The defects found in the code after the experiments were left in place so that it reproduces those results. They are listed in [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).

## Contents

- **Simulations** (`v3/src/main/simulations/`): a D2Q9 lattice-Boltzmann solver with Zou-He boundaries and time-averaged momentum-exchange forces, and a lattice-spring static solver with two materials and a travelling-load rating.
- **Optimizers** (`v3/src/main/optimizers/`): the genetic algorithm (with NSGA-II), simulated annealing (with an AMOSA-style rule), the random-search control, and the LLM agent with two backends (Anthropic Claude, and gpt-oss through OpenRouter).
- **Experiments** (`v3/experiments/`): the resumable batch runner and the experiment matrices of the thesis's single-objective and multi-objective chapters (`spec_ch5.py`, `spec_ch6.py`).
- **Web UI** (`v3/src/main/ui/`): a Streamlit app for running optimizations, editing designs by hand, the cross-simulation study, and browsing past runs.
- **Tests** (`v3/src/test/`): 35 physics validation tests for the two solvers and test suites for every optimizer.

## Setup

```bash
cd v3
python -m venv venv
source venv/bin/activate
pip install -r src/requirements.txt

# Run the tests
pytest src/test/ -v
```

The LLM agent needs an API key for the chosen provider:

```bash
export ANTHROPIC_API_KEY=<your-key>      # Claude (default provider)
export OPENROUTER_API_KEY=<your-key>     # gpt-oss through OpenRouter
```

## Reproducing the thesis results

The run records (every run's configuration, per-iteration history, best designs, Pareto archives, and the full LLM transcripts) are archived at https://drive.google.com/drive/folders/1VH7P1NsCp7Dy_HTQxabpKJ1hkzpeWQ90. Extract them into `v3/runs/` and open them in the web UI's Run Browser.

To re-run the experiments, use the batch runner. It skips the LLM rows by default, and `--include-llm` adds them (these call the provider APIs, which cost money). `--list` prints the plan without running anything.

```bash
cd v3
python experiments/run_experiments.py --spec spec_ch5
python experiments/run_experiments.py --spec spec_ch6
```

Seeded genetic-algorithm, simulated-annealing, and random-search runs are exactly repeatable. Agent runs are not, since neither API offers reliable seeding, so a re-run reproduces them only in distribution.

## Web UI and demos

```bash
cd v3
streamlit run src/main/ui/app.py

python demos/fluid_dynamics/demo_visualizations.py
python demos/bridge/demo_visualizations.py
python demos/genetic_algorithm/demo_visualizations.py
python demos/simulated_annealing/demo_visualizations.py
python demos/llm_agent/demo_visualizations.py
```

## Hardware used for the thesis runs

- CPU: Intel i7-12700KF at 3.6 GHz
- RAM: 16 GB DDR4
- OS: Ubuntu 24 under WSL (Windows 11)

## License

MIT. See [`LICENSE`](LICENSE).
