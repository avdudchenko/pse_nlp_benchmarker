# Solver-option sweeps: plan

Status: implemented (2026-12-15), not yet run in CI. This plan implements milestone L1
(solver-option benchmarking) in [PLAN.md](PLAN.md).

Where things are:

- Sweep definitions: `src/pse_nlp_benchmarker/sweeps/*.yaml` (format in
  `sweeps/__init__.py`). There are seven sweeps: `bound_push`, `tolerances`,
  `linear_algebra`, `scaling`, `objective_scaling`, `barrier` and `globalization`, with
  71 variant configs in all. All 71 pass the preflight (`pse-bench sweep preflight`, on
  2026-12-15 with Ipopt 3.13.2 and Pounce 0.20.0).
- Two Pounce findings from the preflight:
  - Pounce refuses `least_square_init_duals`, so `lsq_duals` is Ipopt-only.
  - With `l1_exact_penalty_barrier=yes`, Pounce reports Optimal on the toy problem but
    returns a point that violates a constraint by 4.5%. Verification rejects it. The
    variant stays in the sweep, because measuring that is what the sweep is for.
- Phase 0: `diagnostics.py`, `sweeps/screening.py`, `pse-bench sweep screen-set`.
- Analysis and the promotion rule: `sweeps/analysis.py`, `pse-bench sweep rank`.
- Stages: `pse-bench sweep plan|run|preflight` and `.github/workflows/sweep.yml`.
- Options page: `report/build.py` (`options_page`).

### Phase 0 result (2026-12 runs, all OSes)

- The push moved a converged start on 33 of 37 problems, so "moved" alone selects
  nothing. The bound-push screening set keeps the 14 problems where it cost something:
  an unsolved case, a median of 100+ iterations, or failures on the initialized tracks.
- The other sweeps screen on the 11 problems where a base config fails a scored square
  or optimize case.
- Cold-only failures are left out of both sets. Every sweep runs the cold track as its
  regression check.

## Goals

1. Find Ipopt and Pounce options that fix **bound-push** failures, where a solve starting
   from a converged point is moved off it before the first step.
2. Find other Ipopt and Pounce options that improve reliability on WaterTAP and PrOMMiS
   problems.

Sweeps run on the newest setup only: `ipopt_v2_presolve` and `pounce_v2_presolve`
(Pounce 0.20). Option variants are separate configs, run by a sweep stage and reported
on an Options page on the main site. A variant that clearly wins joins the monthly
matrix.

## Evidence from the 2026-12 results

The `square` and `optimize` tracks start from a cached, converged state, so iteration 0
should already be feasible. In the 2026-12 Linux logs it often isn't. The primal
infeasibility at iteration 0 (`inf_pr`, before any step) is large:

| Problem (square/base) | `inf_pr` at iteration 0, `ipopt_v2` | `ipopt_v2` | `ipopt_v2_presolve` |
|---|---|---|---|
| idaes.hda_distillation | 1.0e5 | 3000 iterations, failed | 3000 iterations, failed |
| idaes.hda_flash | 1.0e5 | 23 | 667 |
| watertap.seawater_ro | 3.8e6 | 9 | 257 |
| watertap.oaro | 3.6e4 | 4 | 115 |
| prommis.uky | 7.1e3 | 6 | 71 |

The v2 configs set `bound_relax_factor=0`. Every variable sitting on a bound is then
moved inward by `bound_push` / `bound_frac` (default 1e-2), and the converged point is
lost.

`idaes.subcritical_boiler` fails in all v2 rows for a different reason. It starts
feasible (`inf_pr` 9.6e-7) and fails only because `tol=1e-8` can't be reached.
`ipopt-idaes`, with `tol=1e-6`, accepts the start at iteration 0. It belongs with the
tolerance options in Part 2.

Non-cold failures across all solvers, by status: `max_iter` 414, `solver_error` 372,
`infeasible` 258, `restoration_failed` 92.

## Phase 0: find the affected cases from existing logs

No new runs are needed for this phase.

1. Parse `inf_pr` and `inf_du` at iteration 0 in
   [ipopt_log.py](src/pse_nlp_benchmarker/solvers/ipopt_log.py). Record them, with the
   restored state's residual measured before the solve, as a new optional field in
   `results.json` (allowed under schema v1).
2. Apply this to the 2026-12 log archives for all three OSes. A case is
   **push-sensitive** when iteration-0 `inf_pr` is far above the state's own residual.
3. The push-sensitive problems form the **screening set**, expected to be 10-12 problems.

The field stays useful after Phase 0: it shows directly whether a variant kept the
starting point.

## Phase 1: variant machinery

- **Definition.** A variant is a base solver plus option overrides, declared in a sweep
  file:

  ```yaml
  # sweeps/bound_push.yaml
  base: [ipopt_v2_presolve, pounce_v2_presolve]
  variants:
    bp_1e-8: {bound_push: 1e-8, bound_frac: 1e-8, slack_bound_push: 1e-8, slack_bound_frac: 1e-8}
  ```

  This creates ids such as `ipopt_v2_presolve+bp_1e-8`, the naming PLAN.md L1 uses.
- **Registry.** Adapters are created from the sweep files at load time, through the
  existing `options=` argument of `IpoptV2` and `PounceV2`.
- **Options check.** The expected options in
  [options.py](src/pse_nlp_benchmarker/solvers/options.py) are the base's plus the
  overrides, so option drift is still caught.
- **Report pairing.** `family_and_variant()` in
  [report/data.py](src/pse_nlp_benchmarker/report/data.py) strips `+tag` first.
  Variants pair with their base and take no palette slot.
- **Results.** New optional per-case fields `variant_of` and `option_overrides`.
- **Preflight.** Each variant solves the toy problem once before a sweep. A misspelled
  option name makes Ipopt or Pounce stop with an error, so the preflight catches it.
- **CLI.** `pse-bench sweep run <sweep> [--screen]`, where `--screen` runs only the
  screening set. `pse-bench run --solvers ipopt_v2+bp_1e-8` also works.

## Part 1: bound-push sweep

Base solvers: `ipopt_v2_presolve` and `pounce_v2_presolve`. Presolve makes the bound-push
problem worse in several cases (seawater_ro: 9 iterations without presolve, 257 with;
oaro: 4 vs 115), so the presolve rows are where the gains should be largest.

| Tag | Options | Question |
|---|---|---|
| `bp_1e-4`, `bp_1e-6`, `bp_1e-8` | `bound_push`, `bound_frac`, `slack_bound_push`, `slack_bound_frac` set to the value | How small does the push need to be? |
| `bp_1e-8+mu_1e-6` | the above plus `mu_init=1e-6` | The CCRO `WARM_START_OPTIONS` set |
| `mu_1e-6`, `mu_1e-4` | `mu_init` only | Does a small starting barrier alone keep iterates near the start? |
| `ws_1e-8` | `warm_start_init_point=yes`; `warm_start_bound_push`, `warm_start_bound_frac`, `warm_start_slack_bound_push`, `warm_start_slack_bound_frac`, `warm_start_mult_bound_push` = 1e-8 | Ipopt's warm-start route |
| `ws_1e-8+mu_1e-6` | the above plus `mu_init=1e-6` | Full warm start |
| `brf_1e-8` | `bound_relax_factor=1e-8`, `honor_original_bounds=yes` | Relaxed bounds, so a variable on its bound isn't pushed (Ipopt's default) |
| `brf_1e-8+bp_1e-8` | both | Combined |
| Pounce only | `warm_start_recentering`, `warm_start_target_mu` | Pounce's own warm-start controls |

Things to watch:

- **Cold starts are the control.** A large push protects starts that sit on bounds, so
  smaller pushes will probably hurt the `cold` track. The sweep includes `cold` to
  measure that.
- **A different local solution is not a win.** The existing agreement check against the
  ground truth flags it.
- **Warm start without duals.** A full Ipopt warm start uses both parts of the previous
  solution: the variable values (primal) and the multipliers (duals: constraint
  multipliers and bound multipliers `zL`/`zU`). The cached states hold only variable
  values and scaling factors, so `ws_*` warm-starts the primal point and Ipopt guesses
  the multipliers. Storing them means saving the `dual`, `ipopt_zL_out` and
  `ipopt_zU_out` suffixes from the solve that produces each state, passing them back in
  as `ipopt_zL_in`/`ipopt_zU_in`, and rebuilding every state. Proposed as a follow-up,
  only if `ws_*` looks promising.

## Part 2: other options

In expected order of impact.

1. **Tolerances.** `tol` 1e-6 vs 1e-8; `acceptable_tol`, `acceptable_iter`. Solutions are
   verified independently at a relative residual of 1e-6, so a looser `tol` is a fair
   comparison.
2. **Pivoting and linear algebra.** Many of these models are badly conditioned.
   - Ipopt: `ma27_pivtol` (default 1e-8; try 1e-4 and 1e-2), `ma27_pivtolmax`,
     `linear_system_scaling=mc19`.
   - Pounce: `feral_pivtol`, `feral_scaling`.
3. **Scaling.**
   - `nlp_scaling_max_gradient`: 10 and 1e3 (default 100).
   - `nlp_scaling_min_value`.
   - `obj_scaling_factor`, optimize track only (cost objectives can be very large).
4. **Barrier strategy.** `mu_strategy=adaptive` with `mu_oracle` = `quality-function`,
   `probing` or `loqo`; `adaptive_mu_globalization`.
5. **Multiplier initialization.** `bound_mult_init_method=mu-based`,
   `constr_mult_init_max` (try 0), `least_square_init_duals`.
6. **Restoration and globalization.** Infeasible and restoration-failed results are
   about a third of non-cold failures.
   - Ipopt: `required_infeasibility_reduction`, `max_soc`,
     `watchdog_shortened_iter_trigger`, `alpha_for_y=safer-min-dual-infeas`, `recalc_y`.
   - Pounce: `l1_fallback_on_restoration_failure=yes` (off by default),
     `l1_exact_penalty_barrier`.
7. **Pounce second-opinion ladder (new in 0.20).** `second_opinion` (the ladder of
   re-solves after a local-infeasibility verdict) and `second_opinion_budget_factor`
   (how much extra work it may spend).

Not planned:

- `fixed_variable_treatment`: Pyomo removes fixed variables from the `.nl` file.
- `hessian_approximation=limited-memory`: the Hessians here are small, so it is unlikely
  to help.
- Pounce retries on vs off: the existing "solved on first attempt" metric answers this.

## Phase 2: report and CI

- **Options page, on the main site.** One section per sweep. For each variant against its base, paired by
  case:
  - cases gained and lost;
  - change in verified-solved rate, by track and step;
  - iteration ratio (geometric mean) on cases both solve;
  - agreement changes.

  Cold-start results are a separate regression column.
- **Staged workflow.** The sweep runs as stages, each feeding the next:
  1. **Screen.** Every variant on the screening set, Linux only. Results go to
     `results/sweeps/<sweep>/screen/` on the `data` branch.
  2. **Confirm.** The best 3-4 variants per base on the full problem set and all three
     OSes, scored like a normal run.
  3. **Promote.** A variant that passes the promotion rule is added to `solvers:` in
     `benchmarks.yaml`. From then on it runs in the monthly matrix and appears on every
     page like any other config.

  Stages 1 and 2 are manual dispatch. Promotion is a reviewed PR, not automatic, so the
  monthly matrix only changes on purpose.
- **Promotion rule (proposed).** On the full set, on every OS: more verified-solved cases
  than the base, no lost cases in `square`/`optimize` that the base solved, no new
  agreement failures, and no net loss on `cold`.

## Cost

The current run is about 275 cases per solver config. Part 1 is 10 variants x 2 bases,
about 20 configs, or roughly 5,500 cases on the full problem set. Each sweep therefore
runs on the screening set first (about 1,000-1,500 cases), and only the best variants go
to the full set. Each promoted variant adds about 275 cases per OS to the monthly run.

## Order of work

1. Phase 0 diagnostics.
2. Variant machinery and tests.
3. Bound-push sweep on the screening set.
4. Confirm stage for the best bound-push variants; promotion PR for any winner.
5. Part 2 sweeps: screen, confirm, promote.
6. Options page on the main site.

## Caveats

- Pounce is 0.20.0 (`pounce-solver` and `pyomo-pounce`, both unpinned, so CI already
  installs the latest). Every Pounce option named here exists in the 0.20 binary, but
  the names were read from the binary. Their meanings (`warm_start_recentering`,
  `warm_start_target_mu`, `feral_scaling`, `second_opinion_budget_factor`) need checking
  against Pounce's documentation before use.
- The idaes-ext Ipopt is 3.13.2. Every Ipopt option above exists in that version, but
  the preflight should confirm it on each OS.

## Decided

- Base solvers: `ipopt_v2_presolve` and `pounce_v2_presolve`.
- A clearly winning variant joins the monthly matrix, through the staged workflow above.
- The Options page is on the main site.
- The promotion rule above is accepted.
- Multipliers (duals) are not stored in the cached states for now; `ws_*` warm-starts the
  primal point only.
