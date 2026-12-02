# PSE NLP Benchmarker

Benchmarks NLP solvers on real process models from [WaterTAP](https://github.com/watertap-org/watertap)
and [PrOMMiS](https://github.com/prommis/prommis).

## Solvers

The ground truth is `ipopt-watertap`. The other solvers are:

- Ipopt through the new Pyomo interface
- [Pounce](https://github.com/jkitchin/pounce)
- [Uno](https://github.com/cvanaret/Uno)

These run with and without linear presolve.

## Problems

Problems are solved in three forms:

- square simulations
- optimizations
- easy-to-hard steps in a key design parameter (for example, water recovery)

## Publishing

Results are meant to be published as a website that a monthly GitHub workflow updates.

## Status

Milestone M1 is done: the run loop with the square track and the Ipopt family of
solvers. The design and milestones are in [PLAN.md](PLAN.md).

## Usage

Install:

```bash
pip install -e ".[test,watertap]"
idaes get-extensions          # Ipopt with MA27, plus the PyNumero libraries
```

See what's available:

```bash
pse-bench list
```

Run everything in benchmarks.yaml (writes `results/local/<timestamp>/`):

```bash
pse-bench run
```

Run a subset:

```bash
pse-bench run --problems watertap.ro_erd --solvers ipopt-watertap,ipopt_v2_presolve
```

Rebuild the cached initialized states (for example, after editing a problem config):

```bash
pse-bench state build
```

`python -m pse_nlp_benchmarker ...` works the same way without installing the script.

### How a run works

1. **Initialized state, once per problem.** For each problem, the runner builds the
   flowsheet and runs its configured steps (`problems/configs/<package>/<name>.json`).
   It then caches the initialized model with `ModelState` in `state_cache/`.
2. **One subprocess per case.** Each (problem, track, solver) case runs in its own
   subprocess with a hard timeout. The worker rebuilds the model with only the `setup`
   steps, restores the cached state, solves, and verifies the solution independently
   (unscaled residuals and bound violations). It then compares the options the solver
   actually used, read from its log, with the expected table in `solvers/options.py`.
3. **Merged results.** All cases are merged into `results.json`, which is validated
   against `schema/results.schema.json`.

The output includes each case's solver log and worker output.

## Development

Tests:

```bash
pytest -m unit                     # fast, needs no solver (what CI runs)
pytest -m component                # needs Ipopt and WaterTAP
```

## Layout

```
benchmarks.yaml                  # problems x tracks x solvers + limits
src/pse_nlp_benchmarker/
├── cli.py, runner.py, worker.py # pse-bench, case orchestration, one-case execution
├── problems/                    # JSON problem configs + loader (configs/<package>/*.json)
├── solvers/                     # adapters, Ipopt log parser, expected options table
├── state/                       # ModelState + initialized-state cache
├── metrics.py                   # independent residual / bound verification
├── environment.py               # versions of everything that can change results
└── schema/results.schema.json
```
