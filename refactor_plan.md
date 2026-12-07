# Refactor plan

Simplifications from the code review of 2026-12-07. The review's bugs were fixed
separately. None of the changes below should change results. Each item is one small
change: run `pytest -m unit` after it, and do it in its own commit.

## Core (runner, worker, continuation, metrics, merge)

1. **One worker-subprocess helper.** `run_case_subprocess` and
   `run_continuation_subprocess` (runner.py) each write `spec.json`, delete a stale
   `result.json`, run the worker under the same timeout and load the result.
   - Extract `_run_worker(spec, case_dir, timeout) -> (result | None, rc, timed_out, elapsed, out_path)`.
   - The continuation call fakes a `step/x` case_dir to get `.parent / "_continuation"`;
     pass the continuation directory explicitly instead.
   - Build the continuation spec from (problem, track, step). It currently reuses `spec`
     left over from the last solver in the loop.
2. **Delete `ProblemConfig.needs_initialized_state`.** It always returns True since
   cold start uses the initialized state. The runner check becomes `init_err is not None`.
3. **One `GROUND_TRUTH` constant.** `"ipopt-watertap"` is defined or hard-coded in:
   - `state/cache.py`
   - `continuation.py`: only a placeholder; initialise `out["solver"]` from the config
   - `report/data.py`
   - the `ProblemConfig.ground_truth` default
   - `merge.py` (twice)

   Define it once in `problems/config.py` and import it everywhere else.
4. **One "wanted cases" helper.** The runner keeps cold whatever `--steps` says
   (`s in steps or t == "cold"`). `merge.py`'s placeholders for a dead shard filter on
   `s in steps` only, so they drop cold. Share `wanted_cases(cfg, tracks, steps)`.
5. **`metrics.py` cleanup:**
   - replace the `"fallback_reason" in locals()` test with an initialised `None`;
   - merge the two `len(x)` checks.
6. **Check solver availability before building.** The worker builds and restores the
   model (minutes on some flowsheets) before it reports `solver_unavailable`. Call
   `get_adapter(spec["solver"]).available()` before `prepare_case`.
7. **Merge placeholders.** `merge.py` scores placeholder crash cases with a hard-coded
   rtol of 1e-4. No placeholder ever gets an agreement, so set `scored=False` and the
   exclusion reason directly.

## Problems and state

1. **Validate before parsing.** `parse_problem` (config.py) runs hand-written checks
   before `_schema_errors`. Run the schema first; then these become dead code:
   - the `kind` and entry/key checks in `parse_call`;
   - `if not cfg.track_list` (the schema has `minItems: 1`);
   - `t != COLD` in `tracks()` (the schema enum has no "cold");
   - re-parsing hooks in `_check_section`.
2. **One parse helper in `expr.py`.** `parse_expression` and `check_syntax` repeat the
   relational/numeric kind check; factor it into `_parse(text, resolve, kind)`.
3. **Shared hook helpers:**
   - `hooks/idaes/methanol.py:solve_ground_truth` duplicates
     `hda_common.solve_ground_truth`: import it.
   - `bfb_methane_combustion` and `bfb_oc_oxidation` `build` / `initialize` differ only
     in the property module and the gas component list. Add `build_bfb(props_module)`
     and `initialize_with_state_args(unit, comps, **kw)` to `gas_solid_common.py`;
     the MB hook can use the second as well.
   - `prommis/flotation_kinetic.add_feed_scale` and `prommis/ix_freundlich.add_feed_scale`
     are the same pattern. Move them to `hooks/prommis/common.py`, which
     `prommis/__init__.py` already names but which doesn't exist yet.
   - The HDA vessel-costing loops (`hda_flash.add_costing`, `hda_distillation.add_costing`)
     could become one `cost_vessels(m, mapping)`. Do it only if we accept departing
     from the verbatim upstream copy.
4. **Remove dead code:**
   - `hooks/watertap/__init__.py`: the re-export for older configs; nothing uses it.
   - `scaffold.py`: the `$schema` filter.

## Solver adapters

1. **Drop `get_v2_solver` and `JacobianScaledSolver`** (ipopt_v2.py). Only `IpoptV2`
   uses them, and their `"pounce"` branch is dead. Use what Pounce does:
   - `v2_defaults(...)`;
   - `watertap_jacobian_scaling(...)`, or `nullcontext()` when not scaling.

   `IpoptV2.solve` and `PounceV2.solve` then differ only in the solver object and how
   the log is captured, so they can share one `solve` with a small hook.
2. **One base class for the variant adapters.** `IpoptV2`, `PounceV2` and `Uno` have
   near-identical `__init__`s. Add a `VariantAdapter(presolve, scaling, options)` to
   `base.py`.
3. **One legacy-Ipopt `solve`.** `watertap.py` and `idaes.py` have the same `solve`;
   use one `legacy_ipopt_solve(make_solver, ...)` helper in `base.py`.
4. **`options.py`:**
   - the ma57/ma97/mumps × variant loop appears three times with a hard-coded list;
     make it one loop that imports `LINEAR_SOLVERS` from `ipopt_v2`;
   - build the Pounce and Uno writer configs from a suffix map instead of 12 literal rows.
5. **`IpoptV2.solve`:** the `except` branch re-sets `requested_options` and
   `writer_config`. Set them once, after the `try`.
6. **Small ones:**
   - `IpoptLog.attempts` is used only by a test.
   - Cache `_reporting_pounce_class()` with `functools.cache`.
   - Align the `scaling_mode` labels: `"user-jacobian"` vs `"user-scaling+jacobian"`.

## Report, CLI, CI

1. **Remove dead code:**
   - `build.py`: `self.diff`;
   - `svg.py`: `_fmt`, the unused `prev_y`, and the `"pct"` key that app.js never reads;
   - `data.py`: the unused `fam` in `variant_solvers`;
   - `cli.py`: the local re-imports of `json` and `Path`.
2. **Remove dead CSS:**
   - `.row-label`, the SVG-text `.value` rule and `.dot`;
   - the media-query `main { padding }`, which repeats the default;
   - `.matrix tr[hidden]`, which the browser's own `[hidden]` rule already covers.
3. **Share repeated markup:**
   - a `_tiles(items)` helper for the tile markup (4 copies in build.py);
   - `Report.has_variant(v)` for the "variant has only the ground truth" check
     (4 copies in build.py).
4. **One OS ordering.** build.py reimplements it; use `data._os_order`. Then
   `os_differences` becomes `oses = _os_order(reports)`.
5. **One `history_root(path)`** in versions.py, for the data-branch root detection
   duplicated in `versions.py` and `cli.py`.
6. **One "scored" test.** `cli.py`'s run summary uses `c.get("scored")` (truthy). Use
   `report.data.counted`, so the summary matches the site.

## Deferred (latent issues and open questions)

Not simplifications. Each needs a decision or only matters to future configs.

- **Restoring a state turns Param-linked variable bounds into constants**
  (`ModelState.restore` sets numbers). No config steps such a Param today.
- **Two PrOMMiS hooks create immutable Params that the state doesn't carry**
  (`flotation_kinetic.add_feed_scale`, `ix_freundlich.add_feed_scale`). Make them
  `mutable=True` when they move to `prommis/common.py`.
- **Config checks that run too late:**
  - Constraint names must be unique across the square, optimize and step sections.
    They are checked only at run time; check them in `_semantic_checks`.
  - Units strings are first parsed at case time; parse them when the config loads.
- **`step.optimize.apply` skips the optimize checks:** variables it unfixes never reach
  `check_optimize`. No config uses it.
- **Cache key and solver options:** the solved-state cache key doesn't include the
  ground-truth solver's options (they are code in the adapters). This matters only for
  local caches; CI builds states fresh every run.
- **Change diff:** a case whose `scored` flag flips is reported as solved or lost.
  That is kept on purpose, since a ground truth losing a case should open an issue.
  Labelling those cases separately would make the issue clearer.
- **Uno's report `objective`** is the internal (sign-flipped and/or scaled) value.
  Nothing reads it; drop it or label it.
- **Truncated logs:** the fallback iteration parser misses Ipopt's mashed restoration
  rows (`2r-4.93e-03`) and partial Pounce attempts. It only matters for truncated logs.
