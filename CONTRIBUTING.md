# Contributing

Thanks for helping. This benchmark is only as good as its problems and its solver
configurations, so the most useful contributions are new flowsheets and new solvers.
This page covers the workflow; [README.md](README.md) explains how the benchmark works.

## Set up

```bash
conda env create -f environment.yml        # WaterTAP, PrOMMiS, IDAES examples, Pounce, Uno
conda activate pse_nlp_benchmark_env
idaes get-extensions                       # Ipopt (MA27/MA57/MA97/MUMPS) + PyNumero, if missing
pytest -m unit                             # fast, no solver needed
```

`pytest -m component` needs Ipopt and the flowsheet packages. CI runs both on every
pull request.

## Add a problem

A problem is a JSON config in
`src/pse_nlp_benchmarker/problems/configs/<package>/<name>.json`, with id
`<package>.<name>`. The schema, `problems/configs/schema.json`, describes every key, and
the shipped configs are worked examples.

1. **Scaffold** from the flowsheet module. This writes a starting config from its
   `main()`:

   ```bash
   pse-bench config scaffold watertap.flowsheets.gac.gac --id watertap.gac --run
   ```

2. **Write the config.**
   - `entry`: the build call, then the flowsheet's own steps, each tagged
     `"kind": "setup"` (structural: units, costing, scaling) or `"kind": "initialize"`
     (changes values only: initialization, solves). Follow `main()`'s order.
   - `square`: what to fix or unfix for the simulation (often empty: `main()`'s
     square problem).
   - `optimize`: decision variables, constraints and the objective, preferably the
     flowsheet's own optimization setup.
   - `step`: the target to move from easy to hard (`base`, `small`, `medium`, `large`),
     per track. Use a design parameter that matters: water recovery, feed rate,
     effluent concentration, acid strength.
   - `key_outputs`: the values solutions are compared on (LCOW, recovery, ...).
   - `tracks`: set `["optimize"]` if the flowsheet has no usable square problem.
   - `ground_truth`: the solver the flowsheet's own package solves it with. The
     default is `ipopt-watertap`. PrOMMiS flowsheets whose `main()` uses IDAES
     `get_solver("ipopt_v2")` use `ipopt_v2_presolve`. IDAES flowsheets solved with
     the default `get_solver()` use `ipopt-idaes`, IDAES's solver as it ships. Don't rewrite the model so a
     different solver can solve it.
   - `notes`: record your decisions (formulation, step choice, the direct-solve
     limits you found). Reviewers read them.

   Logic that JSON can't express goes into a hook in
   `problems/hooks/<package>/<name>.py`, referenced as
   `"pse_nlp_benchmarker.problems.hooks.<package>.<name>:<function>"`. Keep hooks
   faithful to the upstream flowsheet.

3. **Check it against the ground truth:**

   ```bash
   pse-bench config validate               # schema and semantics, no solves
   pse-bench config check <package>.<name> # solves every track and step
   ```

   The rules:
   - The initialization, `square/base` and `optimize/base` must be solved **directly**
     by the problem's ground truth.
   - Step cases only need to be **feasible in practice**. `HARD` means the ground truth
     fails directly but reaches the target by continuation (substeps from the base
     point). Those are the cases the benchmark is looking for, so a few are good.
   - `FAIL` means no evidence the target is feasible. Move the step value inside the
     feasible range.
   - Results near a feasibility limit can vary between runs and platforms, so leave
     some margin. CI runs `config check` on Linux.

4. **Add it** to `problems:` in `benchmarks.yaml` and open a pull request. If a
   flowsheet can't be made to work, add it to `excluded:` with the reason instead, so it
   shows on the site.

## Add a solver

1. **Adapter.** Subclass `solvers.base.SolverAdapter`. Give it an `id`, a
   `description`, and `solve(model, log_path, time_limit_s) -> SolveOutcome`. Solve in
   place and write the solver log to `log_path`. If the solver isn't Ipopt-like, set
   `log_family` and parse its log, or return a machine-readable `report`. Implement
   `available()` so a missing install shows as "unavailable", not as a crash.
   `solvers/ipopt_v2.py`, `pounce.py` and `uno.py` are working examples.
2. **Register** it in `solvers/__init__.py`.
3. **Expected options.** Add the exact options the config must run with to
   `solvers/options.py`. The worker compares them with what the solver reports
   using, so an upstream default change can't move results silently.
4. **Linear solvers:** use only those shipped with the solver as installed. Check
   which ones the binary actually runs; option lists often name more.
5. **Report family.** If it starts a new family (an id prefix before
   `_presolve` / `_wtscale`), add a label to `FAMILIES` in `report/data.py`. The
   palette has 8 hues, and all 8 are in use. `ipopt-idaes` has virtual slot 9 (slot
   1's color, a star marker and a dashed line, in `style.css` and `svg.SHAPES`);
   further families show in the neutral "other" color.
6. **Test and enable.** Add a component test that solves the toy problem
   (`test.toy`), then add the id to `solvers:` in `benchmarks.yaml`.

Variants follow the naming `<family>`, `<family>_presolve` (linear presolve on) and
`<family>_wtscale` (WaterTAP Jacobian scaling, presolve off), so the site can pair
them.

## Add an options variant

An options variant is a base config with some solver options changed. Variants live in
sweep files, `src/pse_nlp_benchmarker/sweeps/<sweep>.yaml` (the format is in
`sweeps/__init__.py`). A variant with tag `T` of base config `B` has the id `B+T`, for
example `ipopt_v2_presolve+bp_1e-8`. That id resolves everywhere: in `pse-bench run
--solvers`, in a worker, and under `solvers:` in `benchmarks.yaml`. Its expected options
are the base's with the variant's on top, so the options check needs no new row. Only
configs that take solver options (Ipopt v2 and Pounce) support variants.

To add one:

1. Add it under `variants:` in a sweep file (or add a new sweep file). Tags are unique
   across all sweeps. Use `extends:` to build on another variant and `only:` to limit it
   to some bases.
2. Run `pse-bench sweep preflight <sweep>`. It solves the toy problem with every variant,
   which catches an option name or value the solver rejects.
3. Run the sweep in stages with the `sweep` workflow (or `pse-bench sweep run`):
   - **screen**: every variant on the sweep's screening set, on Linux;
   - **confirm**: the best variants on every problem, on all three OSes.

   The workflow's `sweep` input takes one id, a comma-separated list, or `all`.

   `pse-bench sweep rank` and the site's Options page compare each variant with its base.
4. **Promote** a variant only when it passes the promotion rule on every OS: on square
   and optimize it gains at least one case and loses none, no new disagreements on any
   track, and no net loss on cold starts. Promotion is a pull request that adds the
   variant's id to `solvers:` in `benchmarks.yaml`.

`pse-bench sweep screen-set <run dirs>` proposes screening sets from earlier runs (logs
extracted, e.g. by `pse-bench latest`).

The linear-solver configs (`ipopt_v2_ma57`, ...) predate sweeps: they are full configs
in `solvers/ipopt_v2.py` with rows in `solvers/options.py`. A new config of that kind
names itself after its family, so it pairs with the family's default on the site.

## Results schema

`results.json` is schema v1, frozen at v1.0. Read
[docs/results-schema.md](docs/results-schema.md) before changing what a run records.
Additive optional fields are fine; anything else needs a version bump and a migration.

## Pull requests

- Keep a PR to one problem, one solver, or one change to the core.
- Run `pytest -m unit` and, for problems, `pse-bench config check` on the problems you
  touched.
- CI runs the unit tests, the ground-truth `config check` of every config, the
  component tests, and a smoke benchmark on the toy problem.
