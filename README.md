# PSE NLP Benchmarker

Benchmarks NLP solvers on real process models from [WaterTAP](https://github.com/watertap-org/watertap),
[PrOMMiS](https://github.com/prommis/prommis) and [IDAES](https://github.com/IDAES/idaes-pse)
(the `idaes-examples` flowsheets). The aim is to find solvers that solve
the hard problems the standard setup fails on. A GitHub workflow re-runs everything on
the latest releases every two months, separately on Linux, macOS and Windows, and
publishes the results:

**Results: <https://avdudchenko.github.io/pse_nlp_benchmarker/>**

## What is measured

- **Problems:** 37 flowsheets (19 WaterTAP, 9 PrOMMiS, 9 IDAES), solved in up to three
  forms (tracks):
  - **square:** the simulation, from the initialized state;
  - **optimize:** the flowsheet's own design optimization;
  - **cold:** the square/base problem from an uninitialized point (see Cold starts
    below).

  Square and optimize have a base case and three steps from easy to hard in a key
  design parameter, such as water recovery, feed rate or effluent concentration.
- **Solvers:** 23 configurations.
  - `ipopt-watertap`: WaterTAP's own Ipopt setup.
  - `ipopt-idaes`: IDAES `get_solver()` as shipped.
  - Ipopt through the new Pyomo interface, with MA27, MA57, MA97 and MUMPS.
  - [Pounce](https://github.com/jkitchin/pounce), with its internal retries on.
  - [Uno](https://github.com/cvanaret/Uno): Ipopt-like and filterSQP-like presets.

  Each runs with linear presolve off and on, and with WaterTAP's Jacobian scaling.
- **Ground truth:** each problem's ground truth is the solver its own package uses.
  That is `ipopt-watertap` for WaterTAP, `ipopt-idaes` for the IDAES flowsheets, and
  IDAES `ipopt_v2` for the PrOMMiS flowsheets whose `main()` uses it. On each OS it is
  that OS's own ground-truth run.
  - It must solve the initialization and both base cases directly.
  - Harder steps only have to be feasible in practice: solved directly, reached by
    continuation from the base point, or solved by any solver.
  - Steps the ground truth fails directly are the **hard cases**.
- **Verification:** a solver's claim of success doesn't count until it passes an
  independent check on the unscaled model. Constraint residuals are checked both
  relative to the size of each equation's terms and in the model's scaled variables,
  along with bound violations. Solutions are also compared with the ground truth's.
- **Reliability first:** the main metrics are verified-solved counts and iterations.
  Hosted runners vary, so wall time is only meaningful when differences are large.
- **Cold starts:** each square/base problem is also solved from an uninitialized point.
  - The problem is the same: fixed values, parameters and active constraints come
    from the initialized state. Initialization routines often fix the flowsheet's
    specifications or compute parameters from the solved point, so the setup steps
    alone don't give the same problem.
  - Only the starting point changes: every free variable is put back where the build
    and setup steps leave it, before any initialization runs.
  - A cold case is scored whenever square/base is, because the ground truth already
    solved that problem from the initialized point. It still counts when the ground
    truth fails cold.
  - Every verified cold solution is compared with that initialized-start solution, which
    flags a different local solution.
  - Cold results have their own page and are left out of the other pages' totals.
  - A config opts out with `"cold_start": false`.
- **Operating systems:** Linux, macOS and Windows are separate runs, each scored against
  its own ground truth. Results are never pooled across OSes. The site shows one OS at a
  time (Linux by default), and an **OS differences** page lists the cases whose outcome
  differs between them, e.g. where a flowsheet's scaling holds on one OS but not another.
- **Change tracking:** each run is compared with the same OS's previous run. Changed cases
  are tagged with the package and solver versions that changed, and a "results changed"
  issue is opened.

To add a problem or a solver, see [CONTRIBUTING.md](CONTRIBUTING.md). The results format
and how to reproduce a past run are in [docs/results-schema.md](docs/results-schema.md).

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
pip install -e ".[test,watertap,prommis,pounce,uno]"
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

Only some tracks (`cold` runs the base step only):

```bash
pse-bench run --problems watertap.ro_erd --tracks cold
```

Rebuild the cached initialized and solved states (for example, after editing a problem
config):

```bash
pse-bench state build
```

### Option sweeps

A sweep tests variants of a base config with some solver options changed, such as a
smaller bound push (`src/pse_nlp_benchmarker/sweeps/*.yaml`). A variant's id is
`<base>+<tag>`, for example `ipopt_v2_presolve+bp_1e-8`, and it works anywhere a solver
id does.

```bash
pse-bench sweep list                                   # sweeps and their variants
pse-bench sweep preflight bound_push                   # every variant on the toy problem
pse-bench sweep run bound_push --stage screen          # every variant on the screening set
pse-bench sweep rank results/local/sweep-bound_push-screen-<timestamp>
pse-bench sweep run bound_push --stage confirm --from-screen <screen dir>   # the best, everywhere
pse-bench sweep matrix all --stage screen              # the CI job matrix for several sweeps
```

In CI, the `sweep` workflow runs the stages: screen on Linux, then confirm on all three
OSes. Its `sweep` input takes one id, a comma-separated list, or `all` (the default), so
every sweep can run in one dispatch. It stores the latest run of each sweep and stage on
the `data` branch and rebuilds the site. A
variant that passes the promotion rule on every OS joins the monthly run through a pull
request that adds it to `benchmarks.yaml` (see [CONTRIBUTING.md](CONTRIBUTING.md)).

### Report site

Build the static report for a run, then open `site/index.html`. No server is needed,
and it works from `file://`. Each run is one OS. Every OS gets its own complete site in
`site/<os>/`, with an OS switch in the header, and `site/index.html` opens Linux (or the
first OS present). Two runs from the same OS are refused, because OS results are never
pooled:

```bash
pse-bench report results/local/<timestamp> --out site
# one results directory per OS: site/<os>/ each, with an OS switch in the header
pse-bench report linux-run/ macos-run/ windows-run/ --out site
```

The site has these pages:

- **Overview:** one verified-solved-rate chart for every solver config, and the
  Dolan–Moré performance profiles (iterations and time) for each variant below it. Two
  selectors switch them: **Problems** (all, or one package) and **Start** (initialized,
  or cold start).
- **Step robustness:** solved rate by step size.
- **Presolve & scaling:** paired effects of presolve and of WaterTAP scaling.
- **Hard cases:** steps the ground truth fails directly, and which solvers solve them.
- **Cold start:** each solver's cold start against its own initialized start, and the
  cold-start case table. Its rates and profiles are on the Overview (Start: cold start).
- **Pounce retries.**
- **Options:** solver-option variants (for example a smaller bound push) against their
  base config, from the option sweeps and from any variant promoted to the monthly run.
- **Results matrix:** filterable by package, problem, track and step.
- **Problems:** one page per problem, with solver logs.
- **Changes** and **Trends:** changes since the previous run, and solved rates over
  months, per OS. These need `--history <dir of YYYY-MM/<os>/results.json>`.
- **OS differences:** versions per OS, and the cases solved on some OSes only or whose
  iterations differ by 2× or more.
- **Environment.**

Colors and marker shapes identify solver families. Every chart has a table with the same
numbers.

To rebuild the site from the published runs (each OS's latest, with logs), use a checkout
of the `data` branch:

```bash
pse-bench report $(pse-bench latest data/results --out runs) --out site --history data/results
```

### Problem configs

Problems are JSON files in `src/pse_nlp_benchmarker/problems/configs/<package>/<name>.json`,
validated against `configs/schema.json`.

Start a config from a flowsheet module:

```bash
pse-bench config scaffold watertap.flowsheets.gac.gac --id watertap.gac --run
```

Parse and schema-check every config, without building models:

```bash
pse-bench config validate
```

Solve every track and step with the ground truth. A cold case only has to build into a
square problem; a ground truth that fails cold is listed as `COLD`, not as a failure:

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
   base square problem once with the problem's ground truth and caches that solved
   point. Square/base cases start from the initialized state, and optimize and
   step cases start from the solved state. Cold cases use neither: the worker builds
   the model with its `setup` steps only.
2. **One subprocess per case.** Each (problem, track, solver) case runs in its own
   subprocess with a hard timeout. The worker rebuilds the model with only the `setup`
   steps, restores the cached state, solves, and verifies the solution independently
   (unscaled residuals and bound violations). It then compares the options the solver
   actually used, read from its log, with the expected table in `solvers/options.py`.
3. **Scoring and merged results.**
   - In each (problem, track, step) group the ground truth runs first.
   - If it doesn't reach a verified solution, the group is unscored. Steps can still be
     scored through continuation or another solver, and cold groups through the
     square/base ground truth.
   - Every other solver's `key_outputs` are compared with the ground truth's, which
     flags a different local solution.
   - Everything is merged into `results.json`, which is validated against
     `schema/results.schema.json`.

The output includes each case's solver log and worker output.

## Running in CI

`.github/workflows/benchmark.yml` runs the benchmark on GitHub Actions:

```
plan -> run (one job per problem and OS) -> merge (one per OS) -> publish -> deploy
```

Each merge job combines one OS's per-problem shards with `pse-bench merge` and compares
the result with that OS's previous run. The publish job builds the site (one per OS)
and commits `results/YYYY-MM/<os>/` to the `data` branch. Re-running a month replaces
that month's results for the OSes it ran. The deploy step publishes the site to GitHub
Pages.

- **Scheduled run:** every two months (06:00 UTC on the 1st of Jan, Mar, May, Jul, Sep
  and Nov), with everything in `benchmarks.yaml`, on `ubuntu-24.04`, `macos-26` and
  `windows-2022`. It publishes, compares each OS with its previous run, and opens an
  issue when results changed.
- **Manual run:** start it from the Actions tab (`workflow_dispatch`). Its inputs choose
  problems, solvers and OSes, and `publish` turns committing and deploying on or off. With
  publishing off, the issue text appears in the job summary only.
- **Smoke run:** a pull request runs the same pipeline on the toy problem on every OS,
  without publishing.
- **Pages:** the first deploy needs Settings → Pages → **Source: GitHub Actions**.
  `pages.yml` redeploys from the `data` branch without re-running the benchmark.

## Development

Tests:

```bash
pytest -m unit                     # fast, needs no solver (CI runs it on Linux, macOS and Windows)
pytest -m component                # needs Ipopt and WaterTAP
```

## Layout

```
benchmarks.yaml                  # problems x tracks (square, optimize, cold) x solvers + limits
src/pse_nlp_benchmarker/
├── cli.py, runner.py, worker.py # pse-bench, case orchestration, one-case execution
├── problems/                    # JSON configs, schema, loader, expression parser,
│   │                            # section/step application, scaffold, hooks/
├── solvers/                     # adapters, Ipopt log parser, expected options table
├── state/                       # ModelState + initialized-state cache
├── metrics.py                   # independent residual / bound verification
├── continuation.py              # feasibility of hard steps by continuation
├── versions.py, migrate.py      # run-to-run diff, history, trends; schema migrations
├── report/                      # static site builder
├── environment.py               # versions of everything that can change results; the run's OS
└── schema/results.schema.json
```
