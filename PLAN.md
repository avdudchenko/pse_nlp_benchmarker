# PSE NLP Solver Benchmarker — Plan

Status: draft v3 (2026-12-03). M0–M5 are done; M6 is in review; M7 (PrOMMiS) is implemented; M8 is next.

## Goal

Benchmark NLP solvers on real process models from WaterTAP, PrOMMiS, and possibly other
IDAES-based packages.

**Solvers:**

- `ipopt-watertap`: Ipopt through the legacy Pyomo interface (v1), exactly as WaterTAP's
  `get_solver()` configures it. This is the **ground truth**.
- Ipopt through the new Pyomo interface (v2), with and without linear presolve
- Pounce through the same new interface, with and without presolve
- Uno (two algorithm presets: Ipopt-like and filterSQP-like), with and without presolve

WaterTAP and PrOMMiS flowsheets are designed to solve with `ipopt-watertap`, so every
problem must solve with it. All other solvers are measured against it.

The v2 solvers share one solver factory with explicit, recorded options (section 4), so
differences between the v2 rows come from the solver and presolve, not from setup.

**Questions it should answer:**

- Which solver is most reliable?
- What effect does presolve have on each solver?
- How do interior-point methods compare with SQP on these models?

**Publishing:** results go to an automatically updated web page showing problems solved,
iterations, and wall-clock time. A monthly GitHub workflow reruns everything against the
latest releases and flags result changes caused by a dependency version change.

## 1. Repository layout

```
pse_nlp_benchmarker/
├── pyproject.toml                  # package: pse_nlp_benchmarker
├── benchmarks.yaml                 # problems x tracks x solvers, options, limits
├── src/pse_nlp_benchmarker/
│   ├── problems/
│   │   ├── config.py               # JSON problem-config loader, validator, applier
│   │   ├── expr.py                 # restricted expression parser for configs
│   │   ├── hooks/                  # Python hooks for setup JSON can't express
│   │   │   ├── watertap.py         #   (e.g. adding costing to GAC)
│   │   │   └── prommis.py
│   │   └── configs/                # one JSON file per problem
│   │       ├── watertap/*.json
│   │       └── prommis/*.json
│   ├── state/
│   │   └── model_state.py          # adapted from multiperiod_ccro_analysis ModelState
│   ├── solvers/
│   │   ├── base.py                 # SolverAdapter interface -> RunResult
│   │   ├── nl_adapter.py           # generic NL writer -> executable -> .sol adapter
│   │   ├── watertap.py             # ipopt-watertap (ground truth)
│   │   ├── ipopt_v2.py             # v2 factory (port of ccro ipoptv2.get_solver)
│   │   ├── options.py              # the section 4 options table as data
│   │   ├── pounce.py               # pounce_v2, pounce_v2_presolve
│   │   └── uno.py                  # uno_ipopt / uno_filtersqp (+ presolve)
│   ├── runner.py                   # orchestration, subprocess isolation, timeouts
│   ├── worker.py                   # runs ONE (problem, track, solver) case
│   ├── metrics.py                  # result parsing, residual checks, validation
│   ├── versions.py                 # environment capture + change detection
│   └── report/                     # builds the static site from results JSON
├── results/                        # stored on a `data` branch (section 8)
├── site/                           # generated HTML/JS (GitHub Pages output)
└── .github/workflows/
    ├── benchmark.yml               # monthly cron + manual dispatch
    └── pages.yml                   # rebuild and deploy site
```

## 2. Benchmark tracks

Every problem is benchmarked on up to three tracks. Each track starts from the same
stored, initialized state.

| Track | What is solved | Purpose |
|---|---|---|
| `square` | the flowsheet's square simulation (DOF = 0) at its base point | basic convergence from a good initial point |
| `optimize` | the flowsheet's optimization problem (e.g. cost minimization) | convergence with degrees of freedom and an objective |
| `step` | a key decision parameter is changed by a **small / medium / large** step from the solved base point, then re-solved | robustness to poor starting points, which is how these models are really used in sweeps and design studies |

### Step track

- Each problem names one key decision parameter for each track (`step.square`,
  `step.optimize` in its config), with small, medium and large values from easy to
  hard. For example, RO water recovery goes 50% → 54% / 58% / 62% in the optimize form.
- Steps run in both square and optimize forms.
  - Square: the target variable is fixed at its new value. If the flowsheet doesn't
    fix that variable, the step's `apply` section swaps it in, e.g. GAC frees EBCT and
    fixes `conc_ratio_avg`.
  - Optimize: the target is a fixed variable, or a config Param used in a constraint
    (e.g. GAC's `conc_ratio_avg <= {conc_target}`).
- **Steps are meant to be hard.** The benchmark looks for solvers that solve problems
  the ground truth (ipopt-watertap) fails. So a step only has to be **feasible in
  practice**, not solvable by the ground truth directly (rule changed 2026-12-02, see
  section 4). Evidence of feasibility, in order of preference:
  1. the ground truth solves it directly;
  2. the ground truth reaches it by **continuation**: adaptive substeps from the solved
     base point (`continuation.py`);
  3. any solver in the run reaches a verified solution.

  A step with no evidence is unscored. Step values are tuned with
  `pse-bench config check`, which reports `HARD` for steps reached only by
  continuation and `FAIL` for steps nothing reaches. Example: RO optimize at 65%
  recovery is infeasible (continuation stalls at about 64%, where the salinity limit
  binds). BSM2 at 1.5× influent fails directly with a restoration failure, but
  continuation reaches it in 4 solves.
- **Hard cases** (`hard.html` on the site) are the scored step cases the ground truth
  fails directly. They show which solvers do better than it.
- Where a flowsheet already has a sweep or a decision variable, we use it. Where it
  doesn't, we write one in the config.

**Candidate step parameters, to be confirmed for each flowsheet:**

| Flowsheet | Candidate parameter |
|---|---|
| RO_with_energy_recovery, seawater_RO, lsrro, oaro, MVC, MD | water recovery |
| nf_dspmde | water recovery |
| electrodialysis (full flowsheet) | water recovery |
| gac / ion_exchange | effluent concentration target (an upper-bound constraint on the outlet) |
| BSM2 / ADM1 / electroNP | influent flow or load |
| PrOMMiS | feed rate, acid concentration, or extraction recovery |

### Size of the run

About 20 problems x (square + optimize) x (base + 3 steps) x 11 solver configs gives
roughly 1,800 solves per monthly run (more if Uno gets `_wtscale` rows). The default is **1 timed repeat** per case. Repeats
don't remove runner noise (see section 6), so they're only worth paying for where a
decision depends on time.

## 3. Problems and initialization

Each problem is defined by **one JSON config file** (section 3.1), not a Python wrapper.
The config gives:

- the flowsheet's build and initialize functions
- how to turn the initialized model into the square problem and the optimization problem
- the step parameter

Setup that JSON can't express goes into a small Python **hook** that the config refers to.

**Explicit configs, not auto-discovery.** Flowsheet entry points are inconsistent. Each
config is applied inside try/except, so an upstream API change shows up on the site as
`build_failed` (or `config_failed`) and the rest of the run continues.

### 3.1 Problem configuration (JSON)

**Why it's needed.** Many flowsheets only build and solve a square simulation. They
don't open up degrees of freedom or define an objective. GAC, for example, has no LCOW
and no objective. The config describes how to add those, so writing a new optimization
problem doesn't mean writing new code.

**Order of operations.** Two states are cached per problem:

```
initialized:  build -> all entry steps in order -> capture
solved:       initialized + square section, solved and verified by ipopt-watertap -> capture
```

Each case is assembled from one of them (`problems/apply.py`):

| Case | Assembly |
|---|---|
| square / base | setup steps → restore *initialized* → square section |
| square / step | setup steps → square section → restore *solved* → `step.square.apply` → target value |
| optimize / base | setup steps → square section → restore *solved* → optimize section |
| optimize / step | … optimize section → `step.optimize.apply` → target value |

Optimize and step cases start from the solved square point, following the flowsheets'
own init → solve → optimize order. If the ground truth can't solve the base square
problem, the solved state isn't written, and those cases are `state_failed`.

The worker checks the assembled problem and reports `config_failed` if any of these
fail:

- square: 0 degrees of freedom;
- optimize: more than 0 degrees of freedom, exactly one active objective, and both
  bounds on every decision variable the config unfixes;
- steps: the target is fixed.

`entry.steps` is one **ordered** list, and each step is tagged with a `kind`:

- `setup` steps are structural and are replayed in every worker. They create on-demand
  property components, or add costing.
- `initialize` steps are expensive value-only work, and the restored state replaces
  them.

The list is ordered because setup and initialization can interleave. For example,
seawater RO runs `set_operating_conditions` (setup) → `initialize_system` → `solve` →
`add_costing` (setup) → `initialize_costing`. Implemented in M1
(`problems/config.py`).

**Example**: `configs/watertap/gac.json`, as implemented (`entry.build.kwargs` and
`key_outputs` shortened):

```json
{
  "$schema": "../schema.json",
  "id": "watertap.gac",
  "schema_version": 1,
  "package": "watertap",
  "entry": {
    "module": "watertap.flowsheets.gac.gac",
    "build": {"function": "build", "kwargs": {"cost_contactor_type": "pressure"}},
    "steps": [{"function": "initialize", "kind": "initialize"}]
  },
  "params": {"conc_target": {"value": 0.2}},
  "square": {},
  "optimize": {
    "unfix": [
      {"var": "fs.gac.conc_ratio_replace", "lb": 0.01, "ub": 0.99},
      {"var": "fs.gac.ebct", "lb": 60, "ub": 3600, "units": "s"}
    ],
    "constraints": {"effluent_limit": "{fs.gac.conc_ratio_avg} <= {conc_target}"},
    "objective": {"expr": "{fs.costing.LCOW}", "sense": "minimize"}
  },
  "step": {
    "square": {
      "apply": {"swap": [{"unfix": "fs.gac.ebct", "fix": "fs.gac.conc_ratio_avg"}]},
      "target": {"var": "fs.gac.conc_ratio_avg"},
      "values": {"base": 0.182, "small": 0.15, "medium": 0.1, "large": 0.05}
    },
    "optimize": {
      "target": {"param": "conc_target"},
      "values": {"base": 0.2, "small": 0.15, "medium": 0.08, "large": 0.02}
    }
  },
  "key_outputs": {"LCOW": "{fs.costing.LCOW}", "conc_ratio_avg": "{fs.gac.conc_ratio_avg}"}
}
```

In watertap 1.5–1.8 GAC already builds costing and LCOW, but it has no objective and no
degrees of freedom; its `optimize()` re-solves the square problem. The config therefore
adds the whole optimization formulation, with no hook needed. RO_with_energy_recovery
instead reuses the flowsheet's own `optimize_set_up` as an optimize hook.

**Supported operations:**

| Key | What it does |
|---|---|
| `params` | Creates mutable Params on a `benchmark` block attached to the model. Step targets and constraints can refer to them by name. |
| `fix` / `unfix` | Fixes variables (optionally at a value) or unfixes them, with optional `lb`/`ub`. Optimization decision variables **must** have bounds; the validator rejects configs that don't. |
| `swap` | Unfixes one variable and fixes another at its current value. Usually used in a step's `apply` section, so the step target becomes a fixed variable (GAC: free EBCT, fix `conc_ratio_avg`). |
| `constraints` | Adds named constraints to the `benchmark` block. |
| `objective` | Deactivates any existing objectives, then adds the configured one with its `sense`. |
| `activate` / `deactivate` | Switches existing constraints or objectives on or off by name. |
| `hooks` | Function names, resolved in `entry.module` or as `"package.module:function"`, called as `fn(m, **kwargs)`. Used for what JSON can't express: a flowsheet's own `optimize_set_up`, or `problems/hooks/` functions that absorb API differences between releases. Hooks run before the rest of their section. |
| `step` | Per track (`square`, `optimize`): a target (`{"var": ...}` or `{"param": ...}`), `values` (small, medium, large, plus an optional expected `base`, which is checked and flagged if it changes), optional `units`, and an optional `apply` section run before the value is set. |
| `key_outputs` | Name → numeric expression, recorded for every case and compared with the ground truth (`agreement`, default rtol 1e-4). |
| `units` | Wherever it appears, the value is converted to the component's units with Pyomo's units conversion, so configs can use engineering units. |

**Expressions.**

- Written as strings, with component references in braces: `{fs.unit.var[idx]}`
  resolves through `find_component`, and `{name}` resolves to a config Param.
- Parsed with a restricted Python `ast` walker that allows only numbers, component
  references, arithmetic (`+ - * / **`), comparisons (including ranged `a <= x <= b`),
  and a short whitelist of functions (`log`, `log10`, `exp`, `sqrt`).
- Names that `find_component` can't parse (e.g. `[None]` indices) fall back to a lookup
  map built from the model's own component names.
- There's no `eval`, so a config can only express math, never run code. Anything
  more complex goes in a hook.

**Tooling (`pse-bench config ...`):**

- `config scaffold <module>`: builds and initializes the flowsheet, then writes a
  starting JSON file containing:
  - the entry points it found
  - the fixed variables, as candidate decision variables
  - the existing objectives and costing blocks, if any
  - the current value of every variable it lists, for reference
- `config check <id>`:
  1. Builds and initializes the flowsheet.
  2. Applies each section and checks that every name resolves.
  3. Reports the degrees of freedom for each track: square must be 0, optimize must be
     more than 0.
  4. Checks bounds on the decision variables.
  5. Runs a single ipopt-watertap solve for each track and each step.
  6. Prints a pass/fail summary.

  This also runs in CI on every pull request that changes a config.
- **Schema:** a JSON Schema file (`configs/schema.json`) gives editor autocompletion and
  validation.

**Step direction: easy to hard.** Each step moves the parameter in one direction only,
toward the harder operating regime:

- higher water recovery
- a tighter effluent-concentration limit
- higher influent load

Small, medium, and large are increasingly hard targets in that same direction.

**Step semantics.** Every step solve starts from the restored solved base point, not
from the previous step. Small, medium, and large are therefore independent distances
from the same starting point.

**Initial problem sets:**

- WaterTAP: RO_with_energy_recovery, seawater_RO_desalination, lsrro, oaro, oaro_multi,
  nf, nf_with_bypass, electrodialysis_1stack, electrodialysis_1stack_conc_recirc,
  mvc_single_stage, MD continuous recirculation, gac, ion_exchange_demo,
  dye_desalination, generic_desalination_train, BSM2,
  BSM2_P_extension, BSM2_electroNP_no_bioP, modified ADM1 with translators.
- PrOMMiS: UKy REE flowsheet, solvent extraction, diafiltration, roasting/leaching. The
  list must be confirmed against the current release.

### State storage: ModelState instead of `to_json`

We use the ModelState tool from `multiperiod_ccro_analysis/utils/model_state_tool.py`. It
saves and restores the following by component name:

- variable values, bounds, and fixed state
- constraint active state
- mutable Params
- variable scaling factors
- constraint transform scaling

**Process:**

1. The initialized state is saved once per problem.
2. Each worker rebuilds the model and restores that state before solving.
3. The tracks (`square`, `optimize`, `step`) are applied after the restore, by the
   wrapper.

**Implemented** as a minimal copy in `src/pse_nlp_benchmarker/state/model_state.py`, with
6 unit tests. Changes from the original:

1. **Constraint `scaling_factor` suffix values** are now saved, along with the
   constraint-transform scaling the original already handled.
2. **Objective and Block active states** are saved. These are needed to switch between
   square and optimize forms, and because some initialization routines deactivate
   blocks such as costing.
3. **Structure hash:** SHA-256 over the sorted names of every variable, constraint, and
   objective, replacing `sha256(sum of name lengths)`. A restore onto a model with a
   different structure raises `StateMismatchError`, and so does any stored component
   that isn't found. The original only logged a warning in both cases.
4. **Scaling is authoritative:** scaling factors on the target that aren't in the stored
   state are removed. Re-applying transform scaling is idempotent.
5. **Smaller scope:**
   - Only mutable Params are stored.
   - Names are relative to the model, so the original's string-replace hack is gone.
   - Saves are atomic (write to a temp file, then rename), so parallel workers never
     read half-written files.
   - Output recording is dropped.
6. **`diff_states(a, b, rtol, atol)`** compares two states for the validation gate. It
   is exact by default.

**Restore recipe.** IDAES property packages create some variables and constraints only
when they're first accessed. On RO_with_energy_recovery, `set_operating_conditions`
creates four feed-property variables and four constraints that don't exist after
`build()`. A worker therefore:

1. replays the **structural setup steps** (`build` + `setup`, e.g.
   `set_operating_conditions`), which are cheap,
2. then restores the state, which replaces the expensive `initialize`.

The config's `entry.steps` list tags each step as `setup` or `initialize` (section
3.1). The structure hash catches a setup that's missing steps.

**Found in M1 (seawater RO):**

- **Names that can't be parsed back.** Zero-order costing uses Vars indexed by `None`
  (`...capital_a_parameter[None]`), which `find_component` can't resolve from the name
  string. Restore therefore resolves names through maps built from the target model
  with the same naming that capture uses. This is also faster on large models.
- **Lazily built Param entries.** Mutable indexed Params create entries on first
  access, which can happen during an `initialize` step. Params are therefore stored as
  `[value, parent, index]`, and restore recreates any missing entry through its parent
  (state schema 2).

**First gate result (RO_with_energy_recovery, local, 2026-12-01):**

- Restored state is identical to the fresh state, with zero differences at exact
  tolerance.
- Square solve: 3 iterations for both.
- Optimization: 16 iterations for both, and LCOW agrees to every digit.
- Build + restore took 0.3 s, against 5.0 s for build + initialize.

**Validation gate, per problem:**

1. Do a fresh build + initialize, and separately a build + restore.
2. Compare the two: every variable value must be identical, and so must the maximum
   residual and the active and fixed sets.
3. Both models must then give the same ipopt-watertap iteration count.

A problem that fails the gate falls back to "rebuild + re-initialize in every worker".
That's slower but exact, and the problem is flagged on the site. This gate is also how we
decide whether ModelState is reliable enough. If it turns out to be broadly unreliable,
we switch the default to re-initializing everywhere.

## 4. Solver adapters

### Ground truth: the package's own solver (`ipopt-watertap` by default)

`ipopt-watertap` is the unmodified WaterTAP solver from `watertap.core.solvers.get_solver()`.
It runs through the legacy Pyomo interface and is the "ipopt_v1" of the original goal.
WaterTAP flowsheets are written to solve with it, so it is the default **ground truth**.

**Per-problem ground truth** (owner decision, 2026-12-03): a problem's ground truth is
the solver its own package solves it with, set by the config's `ground_truth` key.
Many PrOMMiS flowsheets solve with IDAES `get_solver("ipopt_v2")`: the Ipopt v2
interface with linear presolve, the model's scaling factors and gradient-based scaling.
Those configs use `ipopt_v2_presolve`, which is that setup with the benchmark's common
tolerances (1e-8) and MA27. If a package's solver handles a model better than
ipopt-watertap, that shows up in the results; the model is not rewritten so that
ipopt-watertap can solve it. Example: the UKy flowsheet's distribution equations
(D ~ 7e8) leave unscaled round-off of ~1e-6, which ipopt-watertap's 1e-8
`constr_viol_tol` cannot meet, while ipopt_v2 on the scaled model solves it, as
upstream does. The ground truth of each problem is recorded in the results
(`settings.ground_truth`) and shown on the site. A solver is not scored on the hard
cases of problems it is the ground truth for.

The rules below apply to each problem's ground truth:

- **What the ground truth must solve** (rule changed 2026-12-02): the initialization,
  the first square solve (`square/base`), and the first optimization
  (`optimize/base`). If it fails one of these, the config or the upstream flowsheet is
  wrong. The case is fixed or excluded, and never counted against other solvers.
- **Harder step cases need not be solved by it.** They only have to be feasible in
  practice (section 2: direct solve, continuation, or any solver), and they are meant to
  include cases it fails. Those are the hard cases.
- **Reference solution.** Solution agreement is judged against the ground truth's
  direct solution. When the direct solve failed, it is judged against its continuation
  solution, if one exists.
- **No agreement tests.** We don't test that `ipopt-watertap` and the v2 interface agree.
  Differences between them are what the benchmark measures. Instead, every config's
  options are explicit, recorded with each run, and checked against the table below.

### v2 solver factory (`solvers/ipopt_v2.py`)

This is a port of `get_solver` from `multiperiod_ccro_analysis/utils/ipoptv2.py`, which
builds `ipopt_v2` or `pounce_v2` through the IDAES `get_solver(solver_options,
writer_config)`. Options the caller has already set are not overwritten.

**Scaling modes:**

| Mode | What it does | Works with presolve? |
|---|---|---|
| `gradient-based` (**benchmark default**) | The NL writer applies the model's `scaling_factor` suffixes (`scale_model=True`). Ipopt's gradient-based scaling is then applied on top. It is computed on the problem *after* presolve, so it fits the reduced problem. For constraints without a factor it follows the ipopt-watertap rule; unlike ipopt-watertap, it also caps user-scaled constraints and scales the objective. | yes |
| `user-jacobian` | `JacobianScaledSolver` reproduces ipopt-watertap scaling exactly. It computes Jacobian constraint factors on the full model (`max_grad=100`, `min_scale=1e-8`), uses `nlp_scaling_method=user-scaling`, and exports the suffixes with `scale_model=False`. Added factors are removed after the solve. | no: the factors are computed on the full model and don't fit the presolved problem |

**Main v2 rows use `gradient-based`**: Ipopt's built-in Jacobian (gradient-based)
scaling, which Ipopt and Pounce implement the same way.

- The scaling method is identical with and without presolve, so each presolve pair
  differs only in presolve.
- It is also identical across solvers, so Ipopt and Pounce are compared on equal terms.

**`_wtscale` rows use `user-jacobian`**, the WaterTAP Jacobian scaling method, with
presolve **off** only, since the factors don't fit a presolved problem.

- These rows test Pounce and the other solvers with the same scaling that
  `ipopt-watertap` uses.
- They are expected to give **nearly identical results** to `ipopt-watertap` and to each
  other, because the scaling and the algorithm are the same.
- This is reported as a consistency signal, not a pass/fail gate. A large deviation is
  flagged on the site as scaling-sensitive or interface-sensitive, which helps explain
  differences in the main rows.

### Options per config

Each run records the effective options read from the solver object. A test checks them
against this table, so a changed upstream default (e.g. a new WaterTAP release) shows up
as a test failure and a version-change note, rather than as a silent change in results.

| Option | `ipopt-watertap` | `ipopt_v2` / `_presolve` | `pounce_v2` / `_presolve` | `ipopt_v2_wtscale` / `pounce_v2_wtscale` |
|---|---|---|---|---|
| `tol` | 1e-8 | 1e-8 | 1e-8 | 1e-8 |
| `constr_viol_tol` | 1e-8 | 1e-8 | 1e-8 | 1e-8 |
| `acceptable_constr_viol_tol` | 1e-8 | 1e-8 | 1e-8 | 1e-8 |
| `bound_relax_factor` | 0 | 0 | 0 | 0 |
| `honor_original_bounds` | no | no | no | no |
| `max_iter` | 3000 (Ipopt default; WaterTAP doesn't set it) | 3000 | 3000 | 3000 |
| `linear_solver` | ma27 (Ipopt default with HSL) | ma27 | feral (no MA27 in Pounce) | ma27 / feral |
| `nlp_scaling_method` | user-scaling + wrapper Jacobian factors | gradient-based | gradient-based | user-scaling + `JacobianScaledSolver` factors |
| `nlp_scaling_max_gradient` | 100 | 100 (Ipopt default) | 100 | 100 (used to compute the factors) |
| `nlp_scaling_min_value` | 1e-8 | Ipopt default | Ipopt default | 1e-8 (used to compute the factors) |
| Pounce internal retries¹ | — | — | **yes** (set explicitly) | — / **yes** |
| writer `scale_model` | — (suffix export) | True | True | False (suffix export)² |
| writer `linear_presolve` | — | False / True | False / True | False |
| writer `skip_trivial_constraints` | — | True | True | True |
| `max_wall_time` | benchmark limit | benchmark limit | benchmark limit | benchmark limit |

¹ `mu_strategy_fallback`, `infeasibility_mu_strategy_retry`,
`infeasibility_perturbed_start_retry`, `dual_divergence_retry`. Unlike Ipopt, Pounce
re-solves a failed problem internally before returning.

The benchmark tests Pounce **only with retries enabled**, to measure its built-in
robustness. All four options are set to `yes` explicitly, so the recorded options don't
depend on Pounce's defaults. This differs from `multiperiod_ccro_analysis`, which turns
them off.

Pounce cases record:

- the number of internal retries, and which retry strategies fired
- iterations per attempt, and total iterations across all attempts
- total wall time, including the retries

The site's headline numbers use totals, which is the cost a user actually pays. It also
shows **"solved on first attempt"** (zero retries). That is the number to compare with
Ipopt's single attempt, so one run supports both views.

² `user-scaling` reads the `scaling_factor` suffix, so the writer must not also apply it.
Pounce supports this, since the variable-suffix bug (#483) has been fixed.

The Uno columns are filled in during M3, once its option names and scaling support are
confirmed (see below).

**Warm-start fallback (not in the default protocol).** The CCRO workflow retries a
failed solve from the same starting point with `WARM_START_OPTIONS`:

- `bound_push`, `bound_frac`, `slack_bound_push`, `slack_bound_frac`: 1e-8
- `mu_init`: 1e-6

The benchmark makes **one attempt with the default options**, with no fallback, so it
measures each solver as configured. Warm start is the first options variant in L1. It is
particularly relevant here: every square and step solve starts from a restored,
converged point, and the default `bound_push` can push variables sitting on their bounds
into infeasibility.

### Generic NL adapter (`solvers/nl_adapter.py`)

Pyomo has no generic v2 adapter for `.nl` solvers. Ours works like this:

1. Write the `.nl` file with Pyomo's NL writer (`scale_model=True`, `linear_presolve`
   on or off, `skip_trivial_constraints=True`).
2. Run the solver executable with the options from the table.
3. Read the `.sol` file back with Pyomo's ASL solution reader.
4. Map variables eliminated by presolve back onto the model.

It is used for Uno. It is also the fallback for Pounce (`pounce` command-line tool) if
the `pyomo-pounce` v2 route turns out not to fit.

### Solver matrix

| Config id | Interface | Scaling | Presolve | Linear solver |
|---|---|---|---|---|
| `ipopt-watertap` | WaterTAP `get_solver()`, legacy Pyomo ipopt (**ground truth**) | user-scaling + Jacobian factors | — | MA27 |
| `ipopt-idaes` | IDAES `get_solver()` as shipped, legacy Pyomo ipopt (ground truth of the IDAES flowsheets; `tol` 1e-6, `max_iter` 200, Ipopt defaults otherwise) | gradient-based | — | MA27 |
| `ipopt_v2` | `ipopt_v2` via the v2 factory | gradient-based | off | MA27 |
| `ipopt_v2_presolve` | same | gradient-based | on | MA27 |
| `pounce_v2` | `pounce_v2` via the v2 factory (`pyomo-pounce`) | gradient-based | off | FERAL |
| `pounce_v2_presolve` | same | gradient-based | on | FERAL |
| `ipopt_v2_wtscale` | `ipopt_v2` via the v2 factory | WaterTAP Jacobian (`user-jacobian`) | off | MA27 |
| `ipopt_v2_<ls>`, `_<ls>_presolve`, `_<ls>_wtscale` (`<ls>` = `ma57`, `ma97`, `mumps`) | the three `ipopt_v2` rows above | as above | as above | MA57, MA97, MUMPS |
| `pounce_v2_wtscale` | `pounce_v2` via the v2 factory | WaterTAP Jacobian (`user-jacobian`) | off | FERAL |
| `uno_ipopt` | NL adapter, `uno_ampl`, Ipopt-like preset | see Uno | off | shipped default |
| `uno_ipopt_presolve` | same | see Uno | on | shipped default |
| `uno_filtersqp` | NL adapter, `uno_ampl`, filterSQP-like preset | see Uno | off | shipped default |
| `uno_filtersqp_presolve` | same | see Uno | on | shipped default |

**How to read it:**

- `ipopt-watertap` is the baseline that every other row is compared with.
- `ipopt-watertap` vs `ipopt_v2` shows the *combined* effect of interface and scaling
  mode, which is the realistic choice a modeler faces. It doesn't isolate either one, by
  design.
- Each presolve pair differs only in presolve, so the effect of presolve can be measured
  for each solver.
- At presolve off, a `_wtscale` row vs the matching main row isolates the scaling method
  (WaterTAP Jacobian vs Ipopt gradient-based) for one solver.
- `ipopt-watertap`, `ipopt_v2_wtscale`, and `pounce_v2_wtscale` should agree closely.
  How far they diverge shows how sensitive each problem is to the interface and to the
  solver implementation when the scaling is held fixed.
- `uno_ipopt` vs `uno_filtersqp` compares interior-point with SQP inside one code base.
- **Linear solvers** (added 2026-12-03, owner decision): each `ipopt_v2` row is repeated
  with every other linear solver in the shipped Ipopt, so `ipopt_v2_ma57_presolve` vs
  `ipopt_v2_presolve` isolates the linear solver. The idaes-ext Ipopt 3.13.2 has MA27,
  MA57, MA97 and MUMPS. It lists MA77 and MA86 but isn't compiled with them ("not
  compiled with the HSL routine you specified"), and has no Pardiso or WSMP. The
  component test `test_linear_solvers.py` checks on each CI platform that the binary
  runs each one (the options check compares Ipopt's banner). With the 8 solver families
  the palette is full, so a new family gets the neutral "other" color.
- **`ipopt-idaes`** (added 2026-12-04, owner decision): IDAES's default solver exactly
  as it ships, for ground-truthing the IDAES flowsheets. Its options are not aligned
  with the other rows (the owner judged WaterTAP's settings better than IDAES's
  defaults, so no `ipopt-idaes` variants are added). On WaterTAP and PrOMMiS problems it
  shows what IDAES's out-of-the-box settings do. On the site it has virtual slot 9:
  slot 1's color with a star marker and a dashed line.

### Uno specifics ([cvanaret/Uno](https://github.com/cvanaret/Uno), MIT)

Implemented in M3 (`solvers/uno.py`).

- **Install.** `pip install unopy` (`.[uno]`). The wheel ships `libuno` (Uno 2.9.3
  with MUMPS 5.9.1) but **no `uno_ampl` executable**, so Uno is not run through the
  `.nl` executable route.
- **Route.** Uno is driven in process:
  1. Pyomo's NL writer writes the problem, with the same `writer_config` as the v2
     rows.
  2. PyNumero's `AmplNLP` evaluates that `.nl` file through the ASL, so derivatives
     are identical to the AMPL solvers' and AMPL external functions are supported.
  3. `unopy` solves it, through callbacks into `AmplNLP`.
  4. The primal solution is loaded back through Pyomo's `ASLSolFileSolutionLoader`,
     the loader `ipopt_v2` uses, which undoes the scaling and back-substitutes
     presolve-eliminated variables.

  Conventions: `AmplNLP` always presents a minimization, its Lagrangian is
  `σf + yᵀg` (`MULTIPLIER_POSITIVE`), and the lower triangle of the Hessian is passed
  to Uno.
- **Scaling.** Uno has Ipopt-style gradient-based function scaling
  (`use_function_scaling`, `function_scaling_threshold` = 100,
  `function_scaling_lower_bound` = 1e-8), so:
  - main rows use it on top of `scale_model=True`;
  - `_wtscale` rows write the WaterTAP Jacobian factors into the `.nl` file
    (`scale_model=True`) with Uno's scaling off and presolve off.
- **Options.** `preset` (`ipopt` or `filtersqp`), `primal_tolerance` and
  `dual_tolerance` = 1e-8, `max_iterations` = 3000, `time_limit`, `logger=INFO` (log
  captured to `solver.log`). The linear solver is the bundled default (MUMPS) and is
  recorded from the log. `unopy` has no effective-options report, so the options
  check compares the options requested.
- **Results.** Status, iterations, CPU time, residuals, evaluation counts and
  subproblem count come from `unopy.Result`. The Uno version, method description and
  linear solver come from the log.
- **Packaging caveat.** The `unopy` wheel installs top-level `bin`, `lib` and
  `include` packages into site-packages. Keep it in a dedicated environment.
- **Context:** published results are on small CUTE problems. How it performs on large
  flowsheets is unknown, which is part of the reason to include it.

**Linear solvers:** each solver uses its shipped default.

- Ipopt uses MA27 (from `idaes get-extensions`) and is not tested with MUMPS, since MA27
  consistently does better.
- Pounce uses FERAL, its built-in Rust solver. It refuses MUMPS and MA27, and MA57 needs a
  custom build.
- If another open-source backend becomes available for a solver, it gets one extra row.
  The aim is coverage, not exhaustive testing.

### Pounce specifics ([jkitchin/pounce](https://github.com/jkitchin/pounce), EPL-2.0)

Implemented in M3 (`solvers/pounce.py`), tested with pounce-solver and pyomo-pounce
0.19.0 (FERAL only; MA57 not compiled).

- **Install.** `pip install pounce-solver "pyomo-pounce[pyomo-v2]"` (`.[pounce]`).
- **Interface.** The adapters use `pyomo_pounce.v2.Pounce` directly. It is a
  subclass of Pyomo's `Ipopt` v2 class, so the NL writer, `writer_config`, option
  passing (command line plus `.opt` file) and `.sol` loading are the same as
  `ipopt_v2`. Defaults come from the shared `v2_defaults`.
- **Retries on.** Every whole-solve retry in 0.19.0 defaults to `yes`:
  - `mu_strategy_fallback`
  - `infeasibility_mu_strategy_retry`, `infeasibility_perturbed_start_retry`,
    `infeasibility_presolve_retry`, `infeasibility_saddle_escape_retry`
  - `feral_infeasibility_scaling_retry`, `feral_increase_quality_retry`
  - `dual_divergence_retry`
  - `filter_theta_roundoff_retry`

  The only exception is `l1_fallback_on_restoration_failure`, which defaults to `no`.
  The four retries in `ipoptv2.POUNCE_RETRY_OPTIONS` are also set explicitly, so the
  options check covers them.
- **Log.** Pounce ignores `output_file`, so its stdout is captured through the v2
  `tee` into `solver.log`. The format follows Ipopt's, with these differences:
  - the banner reads `This is POUNCE version …`;
  - user options are printed as `name value (used|notused)`;
  - timing is `Total seconds in POUNCE`;
  - each attempt prints its own statistics block.

  `notused` options are recorded (`options.unused`). For example,
  `honor_original_bounds` is unused when `bound_relax_factor` = 0, and retry options
  are unused when no retry fires.
- **JSON report and retry tracking.** `--json-output` is a CLI flag, not a
  `key=value` option, so the adapter subclass appends it in
  `Ipopt._process_options`. The report (`pounce.solve-report/v1`) records each retry
  that fired as `statistics.<retry>`, with base and retry status, iteration counts,
  and whether the retry was promoted. Each case records:
  - `retries.count`, `strategies`, `promoted`, and per-retry `records`;
  - `iterations_per_attempt`, from the log;
  - `iterations`, the **total** over all attempts.

  Tested by forcing `max_iter=5`, which makes `mu_strategy_fallback` fire: 2 attempts
  of 5 iterations, 10 in total, and the retry not promoted. If a future Pyomo stops
  calling `_process_options`, the report is missing and retries are counted from the
  log (`retries.source = "log"`).
- **Version check.** `pyomo_pounce.check_binary()` is recorded in the environment:
  bundled vs PATH binary, and build id.
- **Scaling suffixes.** Issue [#483](https://github.com/jkitchin/pounce/issues/483) is
  fixed, and `pounce_v2_wtscale` exports suffixes with `user-scaling` in 0.19.0
  without error.

### RunResult

Every adapter returns the same RunResult. It contains:

- status
- iterations (total across all attempts)
- internal retries: count, which strategies fired, and iterations per attempt (Pounce;
  0 / empty for solvers that don't retry)
- wall time and solver-reported time (totals, retries included)
- objective value
- the verified residual
- the full solver log path
- the exact options used

## 5. Execution protocol

- **Isolation:** each (problem, track, step, solver) case runs in its own subprocess
  (`python -m pse_nlp_benchmarker.worker`). This gives a hard timeout and contains
  crashes to one case.
- **Limits:** a per-case limit (default 600 s), passed both to the solver
  (`max_wall_time`) and to the subprocess. The iteration limit is high (e.g. 3000), so the
  time limit is what normally stops a run.
- **Logs:** full solver logs are kept per case and linked from the site.
- **Windows:** every entry-point script needs an `if __name__ == "__main__":` guard.
  When Pyomo loads its DLLs it starts a helper process, and on Windows that process
  re-imports the main module. Without the guard, the module's code runs again in every
  helper. In the first gate test this inflated initialization from 5 s to 62 s.
- **Local CLI:**
  - `pse-bench run --problems "ro_*" --tracks square,step --solvers ipopt_v2_presolve,pounce_v2_presolve`
  - `pse-bench report`

## 6. Metrics and how to read them

**Recorded per case:**

- **Status:** optimal / acceptable / infeasible / max_iter / time_limit /
  restoration_failed / solver_error / crash / build_failed / state_failed /
  config_failed.
- **Scored:** false when a base case wasn't solved by the ground truth, or when a step
  target has no feasibility evidence (section 2); `exclusion_reason` says why.
- **Feasibility:** `feasibility.evidence` (ground truth, continuation, or "solved by
  <solver>"), `ground_truth_direct`, and the continuation summary (solves, iterations,
  reached fraction, reference key outputs).
- **Verified solved:** after the solution is loaded, the maximum *unscaled* constraint
  residual and bound violation are checked independently (PyNumero, `metrics.py`). A
  solver's own claim of success isn't counted without this check.
  - Each constraint's violation is divided by the size of its own terms at the solution:
    `max(residual_abs_floor, |bound|, max_j |J_ij x_j|)`, with a floor of 1e-8.
  - The case is verified if that relative residual, and the relative bound violation,
    are both at most `residual_tol` = 1e-6.
  - M3 lowered the floor from 1 to 1e-8. With a floor of 1, the check was absolute for
    equations whose terms are much smaller than 1. Uno's filterSQP preset passed GAC
    square/large that way, while violating `eq_number_bi` by about 25% of that
    equation's size.
  - The first CI run (2026-12-02) showed the opposite problem. On trace quantities,
    such as suspended solids in RO permeate (terms ~0), a 3.5e-13 residual counted as
    3.5e-5 relative against the floor, so good Ipopt v2 and Pounce presolve solutions
    of seawater RO failed. Violations at or below `residual_abs_tol` = 1e-10 now count
    as zero. Genuine violations are well above it (the Uno GAC point: 6.4e-9).
  - **Scaled residual** (owner decision, 2026-12-02): a second test per constraint,
    `viol_i / max_j |J_ij / s_j|`, where `s_j` is the variable's IDAES scaling factor.
    That is the residual in the model's own scaled variables. A constraint passes if
    either measure is at most `residual_tol`, and results record both
    (`max_rel_residual`, `max_scaled_residual`, and the deciding `max_residual`).
    This clears trace-stream noise that the 1e-10 absolute tolerance misses. MVC
    square has a 5e-9 kg/s residual on a water-flow equality with terms ~0: 0.5
    relative, 5e-9 scaled. Genuine violations still fail: the Uno GAC point scales to
    about 2, because the model scales GAC diffusivities by up to 1e14.
- **Solution agreement:** key outputs (recovery, LCOW, objective) are compared with the
  ground-truth (`ipopt-watertap`) solution. This flags convergence to a different local solution.
- **Effort:** iterations, wall time, solver-reported time.
- **Size and environment:** problem size; all package and solver versions; the linear
  solver; OS and CPU; git SHA.

### Timing caveat (shown on the site)

Wall-clock times come from GitHub-hosted runners and **can be inaccurate**. Run-to-run
noise of tens of percent is normal there.

- **Primary metric:** reliability, i.e. the verified-solved count and rate on each track
  and step size.
- **Secondary metric:** iteration counts. These are deterministic and comparable across
  runs.
- **Time:** only differences that are large compared with the noise are meant to be read
  (e.g. more than 2x, or tens of seconds).
- **Defaults on the site:**
  - performance profiles on iterations
  - time profiles with a noise threshold (ratios under 1.5x count as ties)

## 7. Version tracking

Each run uses the **latest release** of watertap, prommis, idaes-pse, pyomo,
pounce-solver, pyomo-pounce, Uno, and the IDAES extensions.

**What each run records:**

- The full resolved environment (`pip freeze` + solver binary versions) in
  `results/YYYY-MM/environment.json`. Any past run can be reproduced from it.
- A diff against the previous run, covering both versions and results.

**Change detection:**

- Results count as changed when a case flips verified-solved status, or its iteration
  count changes by more than 10%, or a solver's solved count changes on any track.
- Changed results are tagged with the dependency versions that changed since the
  previous run, e.g. "watertap 1.5.0 → 1.6.0".

**What happens on a change:**

- The site gets a "changes since last run" panel.
- The trend charts get version markers.
- An auto-opened GitHub issue lists the affected cases.

**Attribution (later phase).** When several dependencies changed in the same month, a
follow-up job reruns only the affected cases. It reverts one changed dependency at a
time, so each change can be attributed to the right package.

## 8. Results storage

- One JSON per run (`results/YYYY-MM/results.json`, `environment.json`), plus
  `latest.json`, all following a versioned schema.
- Stored on a `data` branch so main history stays clean. GitHub artifacts expire, so they
  can't be the long-term record.

## 9. Website (GitHub Pages, static)

- **Overview:** verified-solved counts per solver and track; the presolve effect
  (solver x presolve); performance profiles on iterations and time; the timing caveat.
- **Step robustness:** solved rate vs step size (small / medium / large) per solver.
- **Matrix:** problem x case x solver heatmap of status, iterations, and time, filterable
  by package, track, and tag.
- **Problem pages:** model size, per-case tables, and links to logs.
- **Trends:** solved counts over monthly runs, with version-change markers, plus the
  "changes since last run" panel.
- **Implementation:** plain HTML, one charting library, and a JSON loader, generated by
  `report/build.py`. No server needed.

## 10. GitHub Actions

`benchmark.yml`:

- **Triggers:** `schedule: cron "0 6 1 */2 *"` (every two months since M11; monthly
  before) and `workflow_dispatch`, with inputs for a problem, solver or OS subset.
- **OS matrix (M11):** every run job is (problem × OS) on `ubuntu-24.04`, `macos-26` and
  `windows-2022`; see M11.
- **Steps:**
  1. Install the latest releases and run `idaes get-extensions` (for MA27).
  2. Capture the environment.
  3. Build or validate the initialized states.
  4. Run the matrix over problem shards, to stay within the 6 h job limit.
  5. Merge the shard results, diff them against the previous run, and commit to `data`.
  6. Open an issue if results changed.
  7. Trigger `pages.yml`.

## 11. Milestones

Each milestone has a goal, deliverables, tasks, **exit criteria** (checkable conditions
that mark it done), dependencies, and risks.

Milestones are ordered so that a thin end-to-end slice (run → results → site → CI)
exists early. Problem coverage is then widened on top of a working pipeline, rather than
being built before anything can be seen.

```
M0 ─► M1 ─► M2 ─► M3 ─► M4 ─► M5 ─┬─► M6 ─┐
                                  └─► M7 ─┴─► M8 ─► M9 (v1.0)
     (M6/M7 configs can be written in parallel once M2 is done)
Later: L1 solver options · L2 dependency attribution · L3 cold start · L4 licensed tier
```

---

### M0 — Foundations (done, 2026-12-01)

**Goal:** a repository skeleton and a reliable model-state cache.

**Deliverables:**
- `pyproject.toml` and the package skeleton
- `pse_nlp_benchmarker.state` (the ModelState copy) plus its unit tests

**Tasks:**
- [x] Package skeleton (`src/` layout, pytest config).
- [x] Copy ModelState into this repo with its fixes (constraint scaling suffixes,
      objective and block active states, structure hash, strict errors, `diff_states`).
- [x] 6 unit tests for ModelState.
- [x] First validation-gate check on RO_with_energy_recovery: exact match, same square
      and optimization iterations and LCOW.
- [x] `.github/workflows/tests.yml`: run `pytest -m unit` on every PR and on pushes to
      main (Linux, Python 3.12; Windows optional later).
- [x] `README.md` with a short description, dev install (`pip install -e .[test]`), and
      how to run the tests.
- [x] `.gitignore` covering state caches, local results, logs, and the generated site.
- [x] First commit (branch `m0-foundations`).
- [x] Add a GitHub remote, push, and confirm the workflow passes on a PR (PR #1,
      `pytest` passed in 51 s).

**Exit criteria:**
- `pytest` passes locally and in GitHub Actions on a PR. Met.

---

### M1 — Core run loop: square track, Ipopt family (done, 2026-12-01)

**Goal:** one command runs (problem × solver) cases in isolated subprocesses and writes
a results JSON. Covers 2 problems, the square track, and the four Ipopt configs.

**Outcome (local, Windows, Ipopt 3.13.2 + MA27 from the IDAES binaries):**

| Problem | ipopt-watertap | ipopt_v2 | ipopt_v2_presolve | ipopt_v2_wtscale |
|---|---|---|---|---|
| watertap.ro_erd (265 vars) | 3 it, verified | 3 it, verified | 5 it, verified | 3 it, verified |
| watertap.seawater_ro (393 vars) | 7 it, verified | 7 it, verified | 4 it, verified | 7 it, verified |

- All 8 cases are verified solved, with no option mismatches.
- `ipopt_v2_wtscale` matches `ipopt-watertap` iteration for iteration, as expected.
- Tests: 44 unit tests (run in CI, no solver needed) and 7 component tests (local:
  ModelState gate for both problems, the exit run, ground truth, the options check).

**Changes from the original M1 plan:**

- **Config steps:** `entry` uses one ordered `steps` list, each step tagged `setup` or
  `initialize`, instead of separate `setup` and `initialize` keys. Seawater RO
  interleaves the two (section 3.1).
- **Time limit option:** the IDAES binaries installed locally ship **Ipopt 3.13.2**,
  which has no `max_wall_time`. Adapters detect the Ipopt version and use
  `max_wall_time` on 3.14+ and `max_cpu_time` otherwise; the option used is recorded on
  every case. The runner's subprocess timeout is the hard limit either way.
- **Where results come from:** effective options, iterations, timings and exit status
  are read from Ipopt's own `output_file` (with `print_user_options=yes`). That works
  the same way for the legacy and v2 interfaces; `ipopt_v2` results objects carry no
  iteration count.
- **ModelState fixes:** name resolution that works for `None`-indexed components, and
  lazily built Param entries (section 3, "Found in M1").
- **Test fixtures:** a toy problem (`test.toy`) and fake solvers (`_test_noop`,
  `_test_crash`, `_test_hang`) test the runner's failure handling without Ipopt, so it
  runs in CI.

**Deliverables:**

| File | Purpose |
|---|---|
| `problems/config.py` | minimal config loader: the `entry` section only (`module`, `build`, ordered `steps` tagged `setup`/`initialize`) |
| `configs/watertap/ro_erd.json` | RO_with_energy_recovery config |
| `configs/watertap/seawater_ro.json` | seawater_RO_desalination config |
| `state/cache.py` | build state once per problem, then load it; cache key = problem id + package version + structure hash |
| `solvers/base.py` | `SolverAdapter` interface and `RunResult` dataclass |
| `solvers/watertap.py` | `ipopt-watertap` (ground truth): WaterTAP `get_solver()`, unmodified |
| `solvers/ipopt_v2.py` | v2 solver factory ported from `multiperiod_ccro_analysis/utils/ipoptv2.py` (defaults, both scaling modes, `JacobianScaledSolver`), giving `ipopt_v2` and `ipopt_v2_presolve` |
| `solvers/options.py` | the options table from section 4 as data, plus effective-option capture |
| `worker.py` | runs a single case: build → setup → restore → solve → verify → write JSON |
| `runner.py` | runs the case list, one subprocess per case, with a hard timeout and crash capture |
| `metrics.py` | iteration and time extraction; unscaled residual and bound-violation check |
| `cli.py` | `pse-bench run`, `pse-bench state build` |
| `schema/results.schema.json` | results schema, version 1 |
| `benchmarks.yaml` | problems × solvers × limits |

**Tasks:**
1. `ipopt-watertap` adapter: call `watertap.core.solvers.get_solver()` with no option
   overrides apart from the benchmark's `max_wall_time`. Record the
   watertap-solvers version.
2. v2 factory: port `ipoptv2.get_solver` and record the source commit in a code comment.
   It includes:
   - the defaults from the section 4 table (`tol`, `constr_viol_tol`,
     `acceptable_constr_viol_tol` 1e-8; `bound_relax_factor` 0;
     `honor_original_bounds` no; `max_iter` 3000; MA27/FERAL)
   - writer `skip_trivial_constraints`
   - the two scaling modes, with `gradient-based` as the default
   - `JacobianScaledSolver`
   - the Pounce retry options, all set to `yes`, used in M3

   Rows: `ipopt_v2` (presolve off), `ipopt_v2_presolve` (presolve on), and
   `ipopt_v2_wtscale` (WaterTAP Jacobian scaling, presolve off).
3. Options capture and check: read the effective options from each solver object into
   the `RunResult`, and assert they match `solvers/options.py`. Any drift fails the test.
4. Worker:
   - Takes a JSON case spec as input and writes a `RunResult` JSON plus the solver log.
   - Has a `__main__` guard (Windows).
   - Iterations are read from the solver's result object or log. Time is measured by
     the worker's own wall clock and also taken from the solver's report.
5. Runner: sets a per-case timeout (the solver's own limit plus a margin), records a
   `crash` or `time_limit` status, and merges results into
   `results/local/<timestamp>/results.json`.
6. Verification: after the solution is loaded, compute the maximum unscaled residual
   over active constraints and the maximum bound violation. Set `verified_solved` from
   them (threshold e.g. 1e-6, configurable).
7. Environment capture: Python, OS, CPU, and the versions of pyomo, idaes, watertap,
   watertap-solvers and each solver (from the binary's version output), plus the git
   SHA.

**Checks (tests):**
- **ModelState gate:** fresh initialize vs build + setup + restore must match exactly,
  for both problems.
- **Ground truth:** `ipopt-watertap` solves both problems' square track to
  `verified_solved`.
- **Options:** the effective options of every config match the section 4 table.

There are deliberately no agreement tests between ipopt-watertap and the v2 rows (see
section 4).

**Exit criteria:**
- `pse-bench run --problems ro_erd,seawater_ro --solvers ipopt-watertap,ipopt_v2,ipopt_v2_presolve,ipopt_v2_wtscale`
  writes a schema-valid `results.json` with 8 cases, each recording its effective
  options.
- The checks above pass.
- A forced failure (a test solver that crashes or hangs) is recorded as `crash` or
  `time_limit`, and the rest of the run continues.

**Depends on:** M0.

**Risks:**
- Where the `ipopt` executable comes from (IDAES binaries vs conda). Mitigation: pin it
  to the IDAES binaries and record its path.
- WaterTAP may change `get_solver()` defaults in a release. Mitigation: the options
  check catches it, and M8 attributes it to the version change.

---

### M2 — Config tool, optimize and step tracks (done, 2026-12-01)

**Goal:** the full JSON problem configuration, plus the optimize and step tracks,
working on two problems that exercise every config feature.

**Outcome:**

- **Local run** (Windows, watertap 1.5, Ipopt 3.13.2 + MA27): 3 problems × all tracks
  and steps × 4 Ipopt configs = **68/68 cases verified solved and scored**.
  - No option mismatches.
  - The largest key-output difference against the ground truth is 1.7e-7.
- **GAC LCOW rises as the effluent limit tightens:** 0.503 → 0.543 → 0.610 → 0.707
  $/m³ for `conc_ratio_avg` ≤ 0.20 → 0.15 → 0.08 → 0.02. These match a hand-written
  version of the formulation.
- **CI** (`config-check`, ubuntu-24.04, watertap 1.8.0, idaes-pse 2.13.0, pyomo
  6.11.0): every ground-truth case passes, and so do the component tests.
- **Tests:** 98 unit tests (CI `tests`) and 17 component tests (CI `config-check`).

**Changes from the original M2 plan:**

- **Solved-state stage:** optimize and step cases start from the base square
  solution, solved once by the ground truth (section 3.1, "Order of operations").
- **Steps are defined per track** (`step.square`, `step.optimize`), and each has its
  own target. GAC's square step targets `conc_ratio_avg` through a swap, while its
  optimize step moves the `conc_target` Param.
- **Infeasible steps** are marked `scored: false` with an `exclusion_reason`, rather
  than given a separate `unverified_target` status. The solver's real status is kept.
- **GAC needed no costing hook,** because watertap ≥ 1.5 already builds costing and
  LCOW. The hook path is tested on the toy problem instead. RO uses the flowsheet's
  own `optimize_set_up` as its hook.
- **First version-drift hook.** watertap 1.8 removed
  `seawater_RO_desalination.initialize_costing`, and CI caught it as `build_failed`.
  `hooks/watertap/common.py:initialize_flowsheet_costing` handles both the 1.5 and the 1.8
  costing layout.
- **CI environment findings:**
  - `ubuntu-latest` is now Ubuntu 26.04, which `idaes get-extensions` doesn't support.
    It prints "Unsupported platform" and still exits 0. The job is pinned to
    `ubuntu-24.04` with `--distro ubuntu2404` and fails if Ipopt is missing.
  - The IDAES binaries also need `libgfortran5 libgomp1 liblapack3 libblas3`.
  - CI's Ipopt is also 3.13.2, so the `max_cpu_time` fallback applies there too.
- **Version sensitivity is visible already.** RO optimize/base takes 16 iterations on
  watertap 1.5 locally and 18 on watertap 1.8 in CI. Local results are not
  comparable to CI results unless the versions match.
- **Run overhead:** each case pays about 3–4 s of interpreter + IDAES import + build.
  That's small next to the solves at monthly scale, but relevant for M5 shard sizing.

**Deliverables:**
- `problems/config.py` (full specification from section 3.1)
- `problems/expr.py` (restricted expression parser)
- `configs/schema.json`
- `problems/hooks/watertap/<config name>.py` (per-flowsheet hooks)
- updated `ro_erd.json`
- new `gac.json`
- `pse-bench config scaffold` and `pse-bench config check`
- `.github/workflows/config-check.yml`: runs `config check` on PRs that change configs

**Tasks:**
1. Expression parser:
   - Walks the Python `ast` and allows only numbers, `{component}` and `{param}`
     references, arithmetic, comparisons, and `log`/`exp`/`sqrt`.
   - Rejects everything else with a clear error.
   - Gets thorough unit tests, including attempts to inject code.
2. Config operations: `params`, `fix`/`unfix` with bounds, `swap`, `constraints`,
   `objective`, `activate`/`deactivate`, `hooks`, and unit conversion.
3. The validator rejects:
   - unresolved names
   - decision variables without bounds
   - a square-track degrees of freedom other than 0
   - an optimize-track degrees of freedom of 0 or less
   - step targets that are not fixed variables or config Params
4. Tracks: `square` and `optimize` sections, and `step` (small/medium/large, easy to
   hard). Each step case restores the base state before it runs.
5. Step feasibility: verify each target with `ipopt-watertap`. A target that fails is
   left out of scoring (`scored: false`).
6. Solution agreement: compare each solver's key outputs (listed per config under
   `key_outputs`) with the `ipopt-watertap` solution, and flag a different local optimum.
7. `config scaffold`: builds and initializes the flowsheet, then writes a starting JSON
   with:
   - the entry points it found
   - the fixed variables, as candidate decision variables
   - any costing blocks and objectives
   - the current values of those components
8. Configs:
   - **ro_erd:** square, optimize (LCOW), and a water-recovery step.
   - **gac:** costing hook, LCOW objective, effluent-limit constraint, and a step on the
     effluent target.

**Exit criteria:**
- `pse-bench config check` passes for `ro_erd` and `gac` on every track and step.
- `pse-bench run` produces square + optimize + 3 steps for both problems with all three
  Ipopt configs.
- The expression parser rejects every code-injection attempt in its tests.

**Depends on:** M1.

**Risks:**
- Large steps on GAC may be infeasible. Mitigation: tune the step values during
  `config check` until ipopt-watertap solves the large step.
- Flowsheets whose `initialize` also changes structure. The structure hash catches this;
  the fix is to move those calls into `setup`.

---

### M3 — Pounce and Uno (implemented, 2026-12-02; CI pending)

**Goal:** all open-source configs run on the M2 problems.

**Outcome** (local, `pse_nlp_benchmark_env`: watertap 1.8.0, idaes-pse 2.13.0, pyomo
6.11.0, pounce 0.19.0, unopy 0.4.17 / Uno 2.9.3):

- **Matrix:** 13 configs. That is `ipopt-watertap`; Ipopt v2 ×3; Pounce v2 ×3 (presolve
  off/on, `_wtscale`); and Uno ×6 (`ipopt` and `filtersqp` presets × presolve off/on ×
  `_wtscale`).
- **Pounce** solves and verifies every toy, RO and GAC case (72/72). Every case agrees
  with the ground truth to within 1e-12.
- **Retry tracking** works end to end. A forced test (`max_iter=5`) shows
  `mu_strategy_fallback` firing once: 2 attempts of 5 iterations, 10 in total, retry
  not promoted.
- **Uno** solves the toy problem in every config. On the flowsheets it shows real
  robustness differences, which are benchmark data rather than test expectations:
  - `uno_ipopt` stops with `ALGORITHMIC_ERROR` on GAC square/base. The point is
    feasible, but complementarity stalls at about 3e-3. The presolve and `_wtscale`
    variants solve it.
  - The `filtersqp` variants claim success on GAC square/large at points that fail
    verification (`eq_number_bi`). Uno's feasibility tolerance of 1e-8 is absolute.
  - `uno_filtersqp_presolve` hits the iteration limit on GAC optimize/large, and some
    filterSQP RO optimize cases hit it too.
- **Agreement check:** every case that passes verification agrees with the ground
  truth. Before the verification fix, the agreement check was what caught the
  filterSQP point.

**Changes from the original M3 plan:**

- **No generic `.nl`-executable adapter.** Pounce goes through pyomo-pounce's v2
  interface. The `unopy` wheel ships no `uno_ampl` executable, so Uno runs in process
  over PyNumero's `AmplNLP` on the same `.nl` file (section 4, "Uno specifics").
- **Uno gets `_wtscale` rows,** because it has Ipopt-style function scaling
  (`use_function_scaling` with threshold 100 and lower bound 1e-8).
- **Pounce retries are left at Pounce's own defaults,** apart from the four set
  explicitly, which are already `yes` by default. `l1_fallback_on_restoration_failure`
  stays off (default).
- **`solver_unavailable` status:** a case gets it when the solver package isn't
  installed.
- **Verification floor:** lowered from 1 to `residual_abs_floor` = 1e-8 (section 6).
- **Environment:** `environment.yml` creates `pse_nlp_benchmark_env` with every
  solver. The `unopy` wheel installs top-level `bin`, `lib` and `include` packages,
  so it is kept out of shared environments.

**Deliverables:**
- `solvers/pounce.py`
- `solvers/nl_adapter.py`
- `solvers/uno.py`
- version capture for both solvers
- updated `benchmarks.yaml`

**Tasks:**
1. Pounce:
   - `pyomo-pounce[pyomo-v2]` adapter: `pounce_v2`, `pounce_v2_presolve`, and
     `pounce_v2_wtscale`.
   - Find the first pounce-solver release that includes the #483 fix (variable scaling
     suffixes), and set it as the minimum version for `pounce_v2_wtscale`.
   - Confirm that `writer_config` (`scale_model`, `linear_presolve`) is passed through.
     If it isn't, route Pounce through the NL adapter and the `pounce` executable.
   - Log `pyomo_pounce.check_binary()` and confirm FERAL in the solver banner.
   - Read iterations and timings from `--json-output` where available.
   - Retry tracking: find where Pounce reports internal retries (the JSON report, or the
     log banner and section markers). Record the retry count, which strategies fired,
     iterations per attempt, and the totals. Test this on a case built to trigger a
     retry, e.g. a large step that fails on the first attempt.
2. Generic NL adapter, in this order:
   1. scaling: Ipopt-style gradient-based where the solver supports it, otherwise the
      WaterTAP Jacobian factors
   2. NL writer (`scale_model=True`, presolve on or off)
   3. subprocess call to the solver executable
   4. `.sol` reader
   5. map variables eliminated by presolve back onto the model

   Tested with Ipopt's executable first, where it must agree with `ipopt_v2`.
3. Uno:
   - Get the `uno_ampl` release binaries for Linux and Windows.
   - Confirm the preset names (Ipopt-like and filterSQP-like) and which linear solvers
     are included.
   - Check AMPL external-function support.
   - Four configs: two presets × presolve off/on.
4. Version capture: the pounce-solver / pyomo-pounce versions and binary commit; the Uno
   version.

**Exit criteria:**
- All 11 configs (plus any Uno `_wtscale` rows) run on ro_erd and gac across every track. Results are schema-valid, and
  every case has a status (including `crash`).
- The NL adapter with the Ipopt executable reproduces `ipopt_v2` iterations ±5%.
- Pounce and Uno versions appear in the environment record.

**Depends on:** M2 (M3 could start after M1 if needed).

**Risks:**
- Uno may not ship Windows binaries. Mitigation: Linux only in CI, and document this.
- Uno may have no external-function support, which matters for problems using IDAES
  Helmholtz property packages. Mitigation: mark those cases `unsupported` rather than
  failed.
- The `pyomo-pounce` v2 route might not pass `writer_config` through. Mitigation: use
  the NL adapter with the `pounce` executable.

---

### M4 — Report v1 (local) (implemented, 2026-12-02)

**Outcome:**

- **Command:** `pse-bench report <results dir> --out site` builds a static site that
  needs no server and works from `file://`. It has these pages:
  - Overview: summary numbers, the timing caveat, verified-solved bars, and Dolan–Moré
    profiles for iterations and for time (time ties under 1.5×).
  - Step robustness.
  - Presolve & scaling: paired effects.
  - Pounce retries: solved on first attempt, strategies, promoted retries, extra
    iterations.
  - Results matrix: filterable, with icon and label states and log links.
  - One page per problem.
  - Environment.
- **First full run** (13 configs × 3 problems × all tracks and steps = 221 cases,
  local `pse_nlp_benchmark_env`): 186 cases verified solved.
  - The Ipopt and Pounce families are at 94–100%; Uno is at 59–76%.
  - Presolve raises iterations slightly for Ipopt and Pounce (median ratio 1.06 and
    1.10), costs Pounce one case, and helps Uno filterSQP (0.88).
  - The `_wtscale` rows match their main configs iteration for iteration.

**Changes from the original M4 plan:**

- **No JS chart library.** Charts are inline SVG generated in Python, with about 150
  lines of vanilla JS for crosshair tooltips, the variant selector and the matrix
  filters. The site works offline and from `file://`, and the output is
  deterministic, so tests can check it.
- **Colors identify solver families** (5 categorical slots, palette-validated for
  light and dark mode on adjacent pairs). Presolve and WaterTAP-scaling variants are
  a filter rather than more hues, so a view never shows more than 5 lines. Unknown
  families take free slots in order, and anything past 8 is neutral gray.
- **Every chart has a table with the same numbers.** Four of the five hues are below
  3:1 contrast on white, so the values must be readable without the colors.
- **Problem states** use the reserved status colors and always carry an icon and a
  label.
- **Visual check:** headless Edge screenshots in light and dark mode caught bar text
  scaling with card width and bars with no color in light mode. Both are fixed: bars
  are HTML/CSS, and SVGs are capped at their design width.
- **Tests:** 10 report tests on a hand-built fixture: profile values checked by hand,
  the time tie threshold, unscored exclusion, paired effects, retry summary, escaping
  of untrusted labels on every page, valid embedded chart JSON, and the CLI.

**Goal:** `pse-bench report` turns a results directory into a static site that can be
viewed locally.

**Deliverables:**
- `report/build.py`
- `report/templates/`
- `report/static/` (one pinned charting library)
- `site/` output

**Tasks:**
1. Data layer: load `results.json` (and history, once it exists) and compute:
   - verified-solved counts per solver × track × step size
   - Dolan–Moré performance profiles on iterations and time, with a 1.5× tie threshold
     for time
   - the presolve effect, as paired cases (presolve on vs off) per solver
2. Pages:
   - **Overview:** solved counts, profiles, presolve effect, timing caveat.
   - **Step robustness:** solved rate vs step size, per solver.
   - **Pounce retries:** solved with and without retries (the first-attempt-solved
     rate), the distribution of retry counts, which strategies fired, and the extra
     iterations and time the retries cost, by track and step size.
   - **Matrix:** problem × case × solver heatmap, filterable by package, track and tag.
   - **Problem pages:** model size, per-case tables, log links.
   - **Environment:** all versions.
3. The timing caveat is shown on the overview and on every page that shows time.
4. Snapshot test: build the site from a fixed results fixture and check that its key
   numbers appear in the output.

**Exit criteria:**
- `pse-bench report results/local/<ts>` builds a site from the M3 results. Opened
  locally, it shows every page above without errors in the browser console.
- The snapshot test passes.

**Depends on:** M3.

---

### M5 — CI benchmark run + GitHub Pages (first automated publication) (implemented, 2026-12-02; first dispatched run pending)

**As built** (`.github/workflows/benchmark.yml`):

```
plan ──► run (one job per problem) ──► merge ──► deploy
```

1. **plan** resolves the problems and solvers from `benchmarks.yaml` or the dispatch
   inputs (`pse-bench plan`).
2. **run** is a matrix with one job per problem. Each job builds its own cached states,
   runs every solver, and uploads `shard-<problem>`.
3. **merge**, which runs even when some shards fail:
   1. combines the shards with `pse-bench merge` (missing shards become `crash` cases);
   2. validates the result against the schema;
   3. builds the site with `pse-bench report`;
   4. uploads the results and the site as artifacts;
   5. commits `results/YYYY-MM/{results.json, environment.json, pip-freeze/,
      logs.tar.gz}` and `latest.json` to the `data` branch, replacing that month.
4. **deploy** publishes the site with `actions/deploy-pages`.

`pages.yml` rebuilds and redeploys the site from the `data` branch's `latest.json`
without re-running the benchmark.

**Triggers:**

- `workflow_dispatch` is the real run. It has inputs for problems, solvers, and
  `publish`.
- `pull_request` runs a **smoke** version of the whole pipeline: `test.toy` with four
  solvers. It builds the site as an artifact and doesn't commit or deploy. This lets the
  pipeline be tested in CI before it reaches `main`, since dispatch only works for
  workflows on the default branch.

**Shared setup:** `.github/actions/setup-bench` is a composite action used by both
`config-check` and `benchmark`. It pins ubuntu-24.04, installs the system libraries
and the IDAES binaries, and fails if Ipopt is missing.

**Needs the repository owner:** under Settings → Pages, set **Source: GitHub Actions**.
Until then the `deploy` job fails; everything else, including the `data` branch commit,
still works.

**Changes from the original M5 plan:**

- **No separate state-build job.** A problem's cached states are used only by that
  problem's cases, so each shard builds its own.
- **Shards are per problem, not per (problem × solver group).** Every current problem
  runs well within one job, at about 8 minutes for 13 configs.
- **Logs** are committed as one `logs.tar.gz` per month rather than as loose files,
  to keep the `data` branch small. The deployed site includes them.

**Goal:** a manually triggered workflow runs the M3 problem set on GitHub runners,
stores the results on the `data` branch, and publishes the site.

**Deliverables:**
- `.github/workflows/benchmark.yml`
- `.github/workflows/pages.yml`
- the `data` branch layout
- `environment.json` capture

**Tasks:**
1. One environment per package family. watertap and prommis may pin incompatible
   idaes-pse versions, so each package gets its own job and environment. Each records
   its own `pip freeze`.
2. Install the latest releases, run `idaes get-extensions` (MA27), install
   pounce-solver / pyomo-pounce, and download Uno.
3. Jobs:
   1. **State-build job:** build and validate the initialized states, uploaded as an
      artifact.
   2. **Shard jobs:** a matrix over (problem shard × solver group), each restoring
      cached states. Shard sizes keep each job well under 6 hours.
   3. **Merge job:** combine the shard results, validate them against the schema, and
      commit `results/YYYY-MM/` and `latest.json` to `data`.
4. `pages.yml`: check out `data`, run `pse-bench report`, and deploy to Pages.
5. Triggers: `workflow_dispatch` only. The monthly cron is turned on in M9.

**Exit criteria:**
- A dispatched run completes and the published Pages site shows the M3 results.
- Re-running the same month replaces that month's results rather than duplicating
  them.

**Depends on:** M4.

**Risks:**
- Hosted runner time and RAM limits on large flowsheets (BSM2). Mitigation: per-problem
  `runner: large` tags in `benchmarks.yaml`, and smaller shards.
- Results can't merge if a shard fails. Mitigation: the merge job runs `if: always()`
  and records missing shards as `crash`.

---

### M6 — WaterTAP coverage (implemented, 2026-12-03)

**Outcome:** 19 WaterTAP problems, 136 cases per solver config. A ground-truth
`config check` passes 136/136: 128 solved directly by ipopt-watertap and **8 hard**
(continuation only), with no failures. It took 19 minutes locally (watertap 1.8.0,
idaes 2.13.0).

| Group | Problems | Hard steps |
|---|---|---|
| RO family | ro_erd, seawater_ro, lsrro, oaro, oaro_multi | seawater_ro square 0.62 |
| Membranes / ED | nf, nf_with_bypass, ed_1stack, ed_1stack_conc_recirc, md_recirc, mvc | nf_with_bypass optimize 0.895, ed_1stack_conc_recirc square 0.96, md_recirc square 0.68 |
| Separations / trains | gac, ion_exchange, dye_desalination, generic_train | none |
| Biological | bsm2, bsm2_p, bsm2_electronp, adm1_translators | bsm2 square ×1.5, optimize ×1.2 and ×1.7; bsm2_electronp square ×2.0 |

`oaro_multi` has no usable square problem, so it runs the optimize track only
(`"tracks": ["optimize"]`, starting from the initialized state as its `main()` does): 4
cases, all solved directly. Recovery beyond about 0.555 is unreachable even by continuation.

**Excluded,** with reasons in `benchmarks.yaml` and on the site: the electroNP unit (`has_electroNP=True` is unstable upstream; the
config runs that flowsheet with it off), and the crystallizer (too simple).

**How it was built:** four parallel batches, each tuned with `config check`, then
integrated and re-checked together. Each config's `notes` records its formulation,
step choice and direct-solve limits.

**Findings that changed the core:**

- **Ground-truth rule** (owner decision, 2026-12-02): only the base cases must be
  solved by ipopt-watertap. Steps must be feasible in practice, shown by a direct
  solve, by continuation, or by any solver (sections 2 and 4). Added
  `continuation.py`, `feasibility` on every case, `HARD` lines in `config check`, and
  the "Hard cases" page.
- **Default-only scalar Params:** `ModelState` now recreates scalar mutable Params
  declared with only `default=`, which are first set during initialization (BSM2,
  ADM1). This replaced a workaround hook.
- **Base cases are the plain problem:** `square/base` no longer runs the step's
  `apply` section. A swap there had pinned the target at its unsolved value (OARO).
- **Cache fingerprint:** cached states are keyed by a fingerprint of the config
  content they depend on, so editing a config never reuses a stale state.
- **Verification:** a 1e-10 absolute tolerance for numerically zero residuals (found
  in the first CI run), and a second test on the residual in IDAES-scaled variables
  for trace streams (owner decision; section 6).
- **Hooks layout:** hooks live in `problems/hooks/watertap/<config name>.py`, with
  shared ones in `common.py` (owner decision).
- **Exclusions:** `benchmarks.yaml` `excluded:` is carried into results and shown on
  the overview page.

**Most flowsheets have no hard step.** On most tracks ipopt-watertap solves directly
right up to the feasibility limit (bounds, solubility, washout), and continuation
confirms the wall rather than finding a gap beyond it. More hard cases would need
different specifications, for example a lower fixed pump pressure in the square form.

**Trace-stream residuals (resolved):** mvc square/medium at 0.7 was counted as hard
because of a 5e-9 kg/s residual on a near-zero water-flow equality, which is an
artifact. With the scaled-residual test (section 6) it is solved directly. It was the
only case in the full check that changed. The ed_1stack_conc_recirc square 0.96 case
fails both tests (4.8e-6 relative, 2.1e-6 scaled), so it stays a hard case.

**CI time budget:** about 8.6 s per case in the ground-truth check, including state
builds and continuation. A monthly shard (one problem × 13 solvers, about 104 cases) is
estimated at 10–30 minutes, well inside the 330-minute job limit. This needs a
dispatched run to confirm.

**Goal:** every listed WaterTAP flowsheet has a config that passes `config check`, or
is documented as excluded with a reason.

**Batches**, each delivered as its own PR with a `config check` pass:

| Batch | Flowsheets | Step parameter |
|---|---|---|
| 6a — RO family | seawater_RO (optimize + step), lsrro, oaro, oaro_multi | water recovery |
| 6b — membranes & ED | nf, nf_with_bypass, electrodialysis_1stack, electrodialysis_1stack_conc_recirc (full flowsheet), MD continuous recirculation, mvc_single_stage | water recovery |
| 6c — separations & trains | gac (done in M2), ion_exchange_demo, dye_desalination, generic_desalination_train | effluent concentration target (IX); recovery (train, dye) |
| 6d — biological | BSM2, BSM2_P_extension, BSM2_electroNP_no_bioP, modified ADM1 with translators | influent flow or load |

**Tasks for each flowsheet:**
1. `config scaffold`.
2. Pick the decision variables and bounds.
3. Write hooks where costing or an objective is missing.
4. Set the step values and tune them until ipopt-watertap solves the large step.
5. Pass `config check`.
6. Run the ModelState gate.

**Exit criteria:**
- All batches merged.
- The monthly-size run (all WaterTAP configs × all solver configs) finishes in CI within the job
  budget.
- An exclusions list with reasons is published on the site.

**Depends on:** M5. Configs can be written in parallel with M4/M5 once M2 is done.

**Risks:**
- Flowsheets without an obvious optimization formulation. Mitigation: document the
  decision and formulation in the config's `notes` field; a flowsheet can be in the
  benchmark as square + step only.
- Flowsheet APIs that change between WaterTAP releases. Mitigation: the case shows up as
  `build_failed` / `config_failed` on the site, and the config is fixed in a follow-up.

---

### M7 — PrOMMiS coverage (implemented, 2026-12-03)

**Outcome:** 9 PrOMMiS problems (prommis 1.1.0), 56 cases per solver config. The
combined ground-truth `config check` passes 56/56 locally.

| Problem | Flowsheet | Tracks | Ground truth | Hard steps |
|---|---|---|---|---|
| uky | UKy REE plant (leaching, solvent extraction, precipitation, QGESS costing) | square, optimize | ipopt_v2_presolve | none (steps kept below the run-dependent limit) |
| solvent_extraction | 3-stage steady solvent extraction | square, optimize | ipopt_v2_presolve | none |
| mixer_settler | 3-stage mixer-settler extraction | square, optimize | ipopt_v2_presolve | square large, optimize large |
| diafiltration | 3-stage Li/Co diafiltration cascade, costed | square, optimize | ipopt-watertap | optimize large |
| diafiltration_two_salt | multi-component membrane, LiCl/CoCl2 | square | ipopt-watertap | none |
| diafiltration_cascade | 3×10 membrane superstructure with precipitators | optimize | ipopt-watertap | optimize large |
| cmi_process | CMI magnet recycling process | square | ipopt_v2_presolve | none |
| ix_freundlich | multicomponent ion exchange (Clark), costed | square, optimize | ipopt_v2_presolve | square large |
| flotation_kinetic | Mountain Pass kinetic flotation circuit | square | ipopt-watertap | none |

**Environment:** prommis 1.1.0 needs idaes-pse>=2.13 and pyomo>=6.9.5, the same as
WaterTAP 1.8, so there is no separate environment or CI job (task 2 not needed). It
is the `prommis` extra.

**Skipped:** `nf_brine` (WaterTAP's NF DSPM-DE unit, a near-duplicate of
`watertap.nf`), the UKy-costing diafiltration example (same model as `diafiltration`),
hydrogen decrepitation (42 unknowns), the fixed-recovery and closed-form flotation
variants (linear or near-duplicate), the dynamic mixer-settler, and `uky_fv` (only a
visualizer call).

**Core changes:** the per-problem ground truth (above, section 4); `ModelState` skips
immutable Params (indexed ones yield plain floats) and saves numpy scalars; the
config resolver skips immutable Param entries; `--state-cache` defaults to
`$PSE_BENCH_STATE_CACHE`; the site has a "Verified-solved by package" card and a
ground-truth column.

**Findings:**

- ipopt-watertap's absolute `constr_viol_tol` of 1e-8 is below the round-off of large
  equations (UKy distribution coefficients, CMI enthalpy balances). With the package's
  own ipopt_v2 as ground truth, the upstream models are used unmodified.
- Linux CI exposed the same issue on WaterTAP: `bsm2_electronp`'s mixer MX2
  initialization stalls at a 1.49e-8 round-off violation. Its hook retries a failed
  unit initialization once with `constr_viol_tol` = 1e-6.
- Results near feasibility limits are not always reproducible, even on one platform.
  UKy square at ×2.1 solid feed was reached in one Linux CI run and not even by
  continuation in the next, so its square steps stop at ×1.8, inside the range every run
  solved. Hard-step labels in general can move between runs and platforms.

**Goal:** PrOMMiS flowsheets are added in their own environment.

**Tasks:**
1. Confirm against the current prommis release which flowsheets exist and what their
   entry points are: the UKy REE flowsheet, solvent extraction, diafiltration,
   roasting/leaching.
2. Set up a separate CI environment and job, if the idaes-pse pins conflict with
   watertap.
3. Write configs, hooks, and step parameters (feed rate, acid concentration, or
   extraction recovery), in the same per-flowsheet workflow as M6.
4. Add `package` filters and a PrOMMiS section on the site.

**Exit criteria:**
- At least 4 PrOMMiS problems pass `config check` and appear in a CI run and on the site.

**Depends on:** M5 (can run in parallel with M6).

**Risks:**
- PrOMMiS flowsheets may be larger or slower to initialize. Mitigation: the state cache,
  plus `runner: large` tags.

---

### M8 — Version tracking and change detection (implemented, 2026-12-03)

**Outcome:**
- `versions.py`: `version_diff` (tracked packages, the Ipopt and Pounce executables,
  Python, the benchmarker's git commit), `result_diff`, `load_history` (data branch
  `results/YYYY-MM/`), `trends`, and `issue_markdown`.
- A case changed when it flips verified-solved status or changes iterations by more
  than 10% while verified in both runs. Solved counts per (solver, track) are compared
  over the cases both runs have, so added or dropped problems and solvers are listed
  separately and never count as result changes.
- Each change is tagged with the changed versions that can affect it: its solver
  family's packages and executable, its problem's package, numpy/scipy/Python and the
  benchmarker code. An untagged change happened with no tracked version change and is
  marked as likely run-to-run noise.
- Site: "Changes since last run" (versions, solved-count changes, changed cases) and
  "Trends" (verified-solved rate per solver over months, dashed markers where
  versions changed, and a table).
- `pse-bench changes <run> --history <dir>` writes the issue body and the diff JSON.
  Exit code 0 means results changed; 3 means no change or no earlier run.
- `benchmark.yml` fetches the data branch before building the site, builds with
  `--history`, writes the issue body to the job summary on every run (the dry run),
  stores `changes.json` with the month's results, and opens a "Benchmark results
  changed (YYYY-MM)" issue only on publishing runs with changes (`issues: write`).
  Iteration drift alone doesn't open an issue.
- Tests: `test_versions.py`, two fixture runs that differ in one package version and a
  few outcomes, through the diff, the pages and the issue text.


**Goal:** each run is compared with the previous one, and result changes are tied to
dependency version changes.

**Deliverables:**
- `versions.py` (diff)
- `report/` trends and "changes since last run" pages
- an auto-issue step in `benchmark.yml`

**Tasks:**
1. Version diff: compare the `environment.json` of this run and the previous one. List
   the packages that changed, old → new.
2. Result diff. A case has changed when it:
   - flips its verified-solved status, or
   - changes iteration count by more than 10%, or
   - is part of a change in a solver's solved count on any track.
3. Tag the changed cases with the version changes, and show them in a "changes since
   last run" panel.
4. Trend charts: solved counts per solver over months, with markers where versions
   changed.
5. Auto-issue: when results change, open a GitHub issue listing the affected cases and
   version changes, with a link to the site.

**Exit criteria:**
- Given two fixture runs that differ in one package version and a few case outcomes, the
  diff and the site panel report them correctly.
- In a test repo or a dry-run mode, the issue is opened with the right content.

**Depends on:** M5, plus at least two runs in history. Fixtures can stand in for real
runs to begin with.

---

### M9 — v1.0: scheduled monthly benchmark (in progress, 2026-12-03)

**Done:**
- Monthly schedule (`0 6 1 * *`, 06:00 UTC on the 1st) in `benchmark.yml`. Scheduled
  runs publish; `workflow_dispatch` is kept. `pages.yml` redeploys with the history
  (changes and trends pages).
- Results schema v1 frozen. `docs/results-schema.md` holds the change policy;
  `migrate.py` is the upgrade path every reader goes through;
  `schema/results.v1.frozen.json` and `test_migrate.py` guard v1's surface.
  `settings.ground_truth` is declared.
- `CONTRIBUTING.md`: adding a problem, a solver, an options variant; schema changes.
- README: site link, a summary of the method, and how to reproduce a past run (in
  `docs/results-schema.md`).

**Open:** the `v1.0.0` tag, after the exit criteria below (two consecutive scheduled
runs and the change panel across them) and the owner's go-ahead.


**Goal:** the benchmark runs unattended every month and is documented well enough for
others to contribute.

**Tasks:**
1. Turn on the monthly cron (`0 6 1 * *`) and keep `workflow_dispatch`.
2. Freeze results schema v1 and add a migration note policy.
3. `CONTRIBUTING.md` covering:
   - how to add a problem (scaffold → config → check → PR)
   - how to add a solver (adapter or `benchmarks.yaml` entry)
   - how to add an options variant
4. README: link to the site, a summary of the method (tracks, scaling, verification,
   timing caveat), and how to reproduce a past run from its `environment.json`.
5. Tag `v1.0.0`.

**Exit criteria:**
- Two consecutive scheduled runs finish without manual intervention.
- The site updates after each run.
- The change panel works across them.

**Depends on:** M6, M7, M8.

---

### M10 — IDAES flowsheets (in progress, 2026-12-04)

**Goal:** add the IDAES example flowsheets as a third problem package, ground-truthed
with IDAES's own default solver.

**Decisions (owner, 2026-12-04):**
- New solver config `ipopt-idaes`: IDAES `get_solver()` with no arguments, unmodified
  (legacy Pyomo ipopt, `nlp_scaling_method=gradient-based`, `tol=1e-6`, `max_iter=200`;
  Ipopt's defaults otherwise, including `constr_viol_tol=1e-4`). It is the ground truth
  of every `idaes.*` problem, because those flowsheets are solved with it upstream, and
  it runs on every problem like any other config. No presolve or WaterTAP-scaling
  variants: WaterTAP's settings are judged better, and they're already covered.
- Problems use package prefix `idaes`. Sources: `idaes.models_extra` (in idaes-pse) and
  the `idaes-examples` package, which CI installs with `--no-deps` (its dependencies
  are Jupyter, for the notebooks).
- First batch (about 10): HDA with flash and with distillation, methanol and methanol
  with recycle, the liquid-liquid extractor, the supercritical steam cycle, the
  subcritical boiler, and the BFB and moving-bed gas-solid contactors. Flowsheets that
  need another upstream solver, or that ipopt-idaes can't solve directly at base, are
  excluded with the reason.
- Site: `ipopt-idaes` uses slot 1's color with a star marker and dashed line (palette
  full).

**Done:**
- The `ipopt-idaes` adapter, options table, version tags and report styling;
  `idaes-examples` tracked in the environment and installed in CI.
- 9 configs (ground truth `ipopt-idaes` for all): `idaes.hda_flash`,
  `idaes.hda_distillation`, `idaes.methanol` (square and optimize), and
  `idaes.methanol_recycle`, `idaes.bfb_methane_combustion`, `idaes.bfb_oc_oxidation`,
  `idaes.mb_methane_combustion`, `idaes.supercritical_steam_cycle`,
  `idaes.subcritical_boiler` (square only: no upstream optimization, or for
  methanol_recycle one that needs two passes).
- Upstream solver calls (owner decision 2026-12-04): hda_flash, methanol and
  subcritical_boiler change only `max_iter` of the default solver (5000, 500, 40), and
  the moving-bed contactor solves with `tol=1e-5`. Vanilla `ipopt-idaes` solves every
  base case directly, so it is their ground truth too; each config's notes record the
  upstream call.
- Excluded: the liquid-liquid extractor (34 variables, 1-2 iterations per step).
- Linux config check (PR #14): 240/240 cases pass; the IDAES configs have 7 HARD steps
  (hda_distillation square/large, hda_flash optimize/medium (Linux only),
  mb_methane_combustion square/large, methanol square/medium and large,
  methanol_recycle square/medium and large).
- Two harness fixes found on these models:
  - `metrics.prime_external_functions`: on Windows the IDAES Helmholtz library
    misbehaves if its first call in a process comes through PyNumero (false residual
    of 1318 on the subcritical boiler). The worker and `verify_solution` now evaluate
    the constraints once in Python first, for models with external functions.
  - Pounce adapter: Pounce 0.20 splits the `option_file_name` path at spaces, and
    Pyomo names the file after the model ("Steam Cycle Model"), so every Pounce solve
    failed. The model gets a space-free name during the solve.
- Local timing with all 23 configs (Windows): the slowest problems are
  subcritical_boiler (60 min) and supercritical_steam_cycle (61 min), well inside the
  330-minute job limit. Many configs that use the benchmark's 1e-8 tolerances end at
  max_iter on IDAES models although the points they return are feasible (residuals
  ~1e-13): they don't meet their own convergence test within 3000 iterations, where
  ipopt-idaes (tol 1e-6) converges in 9 (hda_distillation square/base). This is a
  result, not a harness issue.

**Open:** the first full CI run with the IDAES problems.

### M11 — Cold start and per-OS runs (implemented, 2026-12-04; first CI run pending)

**Goal:** find OS-specific problems that degrade a solver or change its behavior (e.g.
WaterTAP flowsheets are known to need better scaling on Linux than on Windows), and
measure how solvers do without initialization. Solver-option benchmarking (L1) is on the
back burner.

**Decisions (owner, 2026-12-04):**
- **OSes are separate runs, never pooled or ranked.** Linux, macOS and Windows each run
  the full matrix, scored against their own ground truth. The site has one complete set
  of pages per OS with a global switch in the header; Linux is the neutral default. The
  package selector stays on the overview (and on the cold page).
- An **OS differences** page lists, case by case, what differs between OSes: verified on
  some OSes only, or iterations differing by 2× or more (and at least 5). It also shows
  the versions per OS, because pip can resolve differently per OS. Nothing is
  aggregated across OSes.
- **Cadence:** all three OSes every two months (`0 6 1 */2 *`), replacing the monthly
  run.
- **Cold start = square only.** A `cold` track (step `base` only): the square/base
  problem from an uninitialized point. The worker restores the initialized state (so
  fixed values, params and active constraints are exactly square/base's), applies the
  square section, then puts every free variable back at the value the build + `setup`
  steps left it (captured before the restore; `case_info.reset_vars` counts them).
  - Why not the setup steps alone (first version): the config check (2026-12-04)
    showed 5 flowsheets whose `initialize` fixes specifications (feed state, unit
    design specs: nf, nf_with_bypass, dye_desalination, ion_exchange,
    subcritical_boiler: 12-24 DOF without it) and prommis.uky, whose `add_costing`
    creates Params valued from the solved flows. Setup-only was a different problem.
  - Scoring: the cold target is the square/base problem, which the ground truth
    solved from the initialized point. So a cold group is scored whenever square/base
    is, with evidence `ground truth (initialized start)` when the ground truth fails
    cold. Every verified cold solution, the ground truth's included, is compared with
    the square/base ground-truth solution, so agreement flags a different local
    solution.
  - Without a square/base reference in the run, the step rule applies (ground truth
    directly, else any solver).
  - Cold cases need the initialized state, like the other tracks.
  - Kept apart: overview, steps, presolve, hard cases, retries and trends count only
    the initialized tracks. The matrix and problem pages show cold cases, and the Cold
    start page has its own rates, profiles and a cold-vs-initialized table.
  - A config can opt out with `"cold_start": false` (reason in `notes.cold_start`).
  - Config check: a cold case that doesn't build into a square problem fails the
    check; a ground truth that fails cold is listed as `COLD`, not a failure.

**Done:**
- Config (`cold_start`, `cold` track), worker (cold assembly), runner (cold scoring),
  config check (`COLD` lines). Results schema: `cold` track and `case_info.start`,
  `environment.os` (additive).
- `environment.os`, `run_os` (falls back to `platform`); `merge` refuses shards from
  more than one OS.
- History per OS (`load_history(..., os_id=)`), with pre-M11 months read as their
  recorded OS; `changes` compares with the same OS only; trends leave out cold.
- Site: `pse-bench report <dir per OS>...` builds `site/<os>/` and a root redirect;
  header OS switch; `cold.html`; `os.html`. `pse-bench latest` copies each OS's latest
  run (with logs) from the data branch, so a run covering only some OSes keeps the
  others on the site (`pages.yml` uses it too).
- CI: setup action for all three runners (apt and `--distro` on Linux only; Pounce and
  Uno optional per OS, so their cases report `solver_unavailable` where no wheel
  exists); benchmark workflow plan → run (problem × OS) → merge (per OS) → publish →
  deploy; data layout `results/YYYY-MM/<os>/`; unit tests on all three OSes.

**Open:**
- First CI run on macOS and Windows: whether `idaes get-extensions` provides working
  binaries on `macos-26` (arm64) and which Pounce / Uno wheels install on each runner.
- Job time on macOS/Windows runners against the 330-minute limit (the slowest IDAES
  problems take about 60 minutes locally on Windows).

### Later milestones (after v1.0)

**L1 — Solver-option benchmarking.** Implemented (2026-12-15); see
[option_sweep_plan.md](option_sweep_plan.md). Variants are defined in sweep files
(`sweeps/*.yaml`) rather than `benchmarks.yaml`, and run in screen / confirm stages by
the `sweep` workflow. The original outline:
- Named option variants defined in `benchmarks.yaml`, such as
  `ipopt_v2_presolve+pivtol_1e-4`. Candidate options:
  - pivoting: `ma27_pivtol`, `ma27_pivtolmax`
  - barrier: `mu_strategy` (monotone vs adaptive), `mu_init`
  - bounds: `bound_push`, `bound_frac`, `bound_relax_factor`
  - scaling: `nlp_scaling_method`, `nlp_scaling_max_gradient`
  - convergence: `tol`, `constr_viol_tol`
  - Hessian: `hessian_approximation`
- An "options" page compares each variant with that solver's defaults (solved rate on
  each track and step size, iteration profiles).
- Variants run less often than monthly (e.g. quarterly), or only on a subset of
  problems, to keep CI cost in check.
- Exit: at least 6 variants are reported for Ipopt and Pounce, with the defaults as the
  baseline.

**L2 — Dependency attribution reruns.**
- When several dependencies changed in the same month and results changed, a follow-up
  job reruns only the affected cases.
- It reverts one changed dependency at a time.
- It reports which package caused each change.

**L3 — Cold-start track.** Done in M11 (square only).

**L4 — Licensed-solver tier.**
- CONOPT and KNITRO, run only when a license secret is configured.
- Shown in a separate site section, so the open-source results stay comparable run to
  run.
- First check that the license terms allow running on CI runners.

## 12. Decisions

### Resolved

- Pounce uses the new Pyomo interface, with presolve on and off, so presolve can be
  compared the same way as for Ipopt.
- Each solver uses its shipped default linear solver: Ipopt with MA27 (no MUMPS), Pounce
  with FERAL. Other open-source backends get added when they become available.
- `ipopt-watertap` (WaterTAP `get_solver()`, the original "ipopt_v1") is the ground truth.
  WaterTAP and PrOMMiS flowsheets are designed to solve with it, so every config must
  solve with it, and it is the reference for step feasibility and solution agreement.
  It is not tested for agreement with the v2 interface.
- v2 solvers (Ipopt, Pounce) are built with a port of `multiperiod_ccro_analysis`
  `ipoptv2.get_solver`. Main rows use Ipopt's built-in gradient-based
  scaling on top of `scale_model=True`, the same with and without presolve, with the
  explicit options in section 4.
- Pounce runs only with its internal retries enabled. Retry count, strategies, total
  iterations and total time are tracked. The site also reports "solved on first
  attempt", so Pounce can be compared fairly with Ipopt's single attempt.
- `_wtscale` rows (Ipopt v2, Pounce v2, and Uno if it supports it) use the WaterTAP
  Jacobian scaling with presolve off. They are expected to match `ipopt-watertap`
  closely; deviations are reported as a consistency signal, not a gate.
- The open-source matrix is:
  - ipopt-watertap
  - Ipopt v2, Pounce v2, and Uno (Ipopt-like and filterSQP-like presets), each with
    presolve on and off
  - `ipopt_v2_wtscale` and `pounce_v2_wtscale`
- Solvers reviewed and excluded:
  - `ipopt_l1`: dropped from idaes-ext 4.0
  - cyipopt: same Ipopt, interface overhead only
  - MadNLP: no Pyomo interface
  - Global and mixed-integer solvers (SCIP, Couenne, BARON, Bonmin): too slow for
    flowsheets, or reduce to Ipopt on an NLP
  - HiGHS: LP/QP only
  - NEOS: sends models to an external service, and its timings aren't comparable
- Tracks are square, optimize, and step (small / medium / large).
- Step parameters: water recovery for the RO family, NF-DSPMDE, and full-flowsheet ED;
  effluent concentration target for GAC and ion exchange. The crystallizer is removed
  because the problem is too simple.
- Problems are defined by JSON configs that unfix variables, add constraints, and add
  objectives after initialization. Python hooks cover setup that JSON can't express, such
  as adding costing.
- Runs use GitHub-hosted runners. Reliability and iteration counts are the primary
  metrics; wall time is read only where differences are large.
- Runs use the latest releases, with version-change detection and attribution.

- ModelState lives in this repo as a minimal copy (`pse_nlp_benchmarker.state`).
- Steps go in one direction, from easy to hard.
- The cold-start track (deferred to the "later" phase at first) is done in M11, square only.
- Each OS is a separate run, never pooled or ranked (M11); Linux is the site's default.
- Solver-option benchmarking (pivtol and similar options) is added to the "later" phase.

### Still open

None at present.
