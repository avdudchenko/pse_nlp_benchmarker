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

Milestones M0–M2 are done. The benchmark currently has:

- the run loop
- JSON problem configs with square, optimize and step tracks
- the Ipopt family of solvers

The design and milestones are in [PLAN.md](PLAN.md).

## Usage

Install the full environment, with WaterTAP, Pounce and Uno:

```bash
conda env create -f environment.yml
conda activate pse_nlp_benchmark_env
```

If IDAES reports no binaries, install Ipopt with MA27 and the PyNumero libraries. They
live in a per-user folder shared by all environments:

```bash
idaes get-extensions
```

You can also install with pip directly, choosing extras:

```bash
pip install -e ".[test,watertap,pounce,uno]"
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

Rebuild the cached initialized and solved states (for example, after editing a problem
config):

```bash
pse-bench state build
```

### Report site

Build the static report for a run, then open `site/index.html`. No server is needed,
and it works from `file://`:

```bash
pse-bench report results/local/<timestamp> --out site
```

The site has these pages:

- **Overview:** verified-solved rates and Dolan–Moré performance profiles (iterations
  and time).
- **Step robustness:** solved rate by step size.
- **Presolve & scaling:** paired effects of presolve and of WaterTAP scaling.
- **Pounce retries.**
- **Results matrix:** filterable.
- **Problems:** one page per problem, with solver logs.
- **Environment.**

Colors identify solver families; presolve and scaling variants are a filter. Every
chart has a table with the same numbers.

### Problem configs

Problems are JSON files in `src/pse_nlp_benchmarker/problems/configs/<package>/<name>.json`,
validated against `configs/schema.json` (PLAN.md section 3.1).

Start a config from a flowsheet module:

```bash
pse-bench config scaffold watertap.flowsheets.gac.gac --id watertap.gac --run
```

Parse and schema-check every config, without building models:

```bash
pse-bench config validate
```

Solve every track and step with the ground truth:

```bash
pse-bench config check watertap.gac
```

`config check` must pass before a config is merged. CI runs it on every PR that touches
problems, solvers or the runner (`.github/workflows/config-check.yml`).

`python -m pse_nlp_benchmarker ...` works the same way without installing the script.

### How a run works

1. **Cached states, once per problem.** For each problem, the runner builds the
   flowsheet, runs its configured steps (`problems/configs/<package>/<name>.json`), and
   caches the initialized model with `ModelState` in `state_cache/`. It then solves the
   base square problem once with the ground truth (`ipopt-watertap`) and caches that
   solved point. Square/base cases start from the initialized state, and optimize and
   step cases start from the solved state.
2. **One subprocess per case.** Each (problem, track, solver) case runs in its own
   subprocess with a hard timeout. The worker rebuilds the model with only the `setup`
   steps, restores the cached state, solves, and verifies the solution independently
   (unscaled residuals and bound violations). It then compares the options the solver
   actually used, read from its log, with the expected table in `solvers/options.py`.
3. **Scoring and merged results.**
   - In each (problem, track, step) group the ground truth runs first.
   - If it doesn't reach a verified solution, the group is unscored.
   - Every other solver's `key_outputs` are compared with the ground truth's, which
     flags a different local solution.
   - Everything is merged into `results.json`, which is validated against
     `schema/results.schema.json`.

The output includes each case's solver log and worker output.

## Running in CI

`.github/workflows/benchmark.yml` runs the benchmark on GitHub Actions:

```
plan -> run (one job per problem) -> merge -> deploy
```

The merge step combines the per-problem shards with `pse-bench merge`, builds the site,
and commits `results/YYYY-MM/` to the `data` branch. Re-running a month replaces it.
The deploy step publishes the site to GitHub Pages.

- **Real run:** start it from the Actions tab (`workflow_dispatch`). Its inputs choose
  problems and solvers, and `publish` turns committing and deploying on or off.
- **Smoke run:** a pull request runs the same pipeline on the toy problem, without
  publishing.
- **Pages:** the first deploy needs Settings → Pages → **Source: GitHub Actions**.
  `pages.yml` redeploys from the `data` branch without re-running the benchmark.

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
├── problems/                    # JSON configs, schema, loader, expression parser,
│   │                            # section/step application, scaffold, hooks/
├── solvers/                     # adapters, Ipopt log parser, expected options table
├── state/                       # ModelState + initialized-state cache
├── metrics.py                   # independent residual / bound verification
├── environment.py               # versions of everything that can change results
└── schema/results.schema.json
```
