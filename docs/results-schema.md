# Results schema

Each benchmark run writes one `results.json`, validated against
`src/pse_nlp_benchmarker/schema/results.schema.json`. A run covers one operating system.
Scheduled runs are stored on the `data` branch as `results/YYYY-MM/<os>/results.json`
(`<os>` is `linux`, `macos` or `windows`), next to `environment.json` and `changes.json`.
Months before M11 hold a single `results/YYYY-MM/results.json`, which readers take as
the OS it records (Linux, in CI). The site's Changes and Trends pages read all of them, so the format has
to stay readable over time.

## Version 1 (frozen at v1.0)

A run has:
- `schema_version`, `run_id`, `started_at`, `finished_at`;
- `settings`: the problems, solvers, tracks and steps, limits and tolerances,
  exclusions, and each problem's `ground_truth`;
- `environment`: package and executable versions, platform, and the benchmarker's git
  commit;
- `cases`: one entry per (problem, track, step, solver). Each has its status, the
  verification result, iterations, times, retries, the options check, key outputs,
  agreement with the reference, scoring and feasibility evidence.

`schema/results.v1.frozen.json` lists v1's required fields and property names, for the
top level, `settings` and a case. `tests/test_migrate.py` fails if any of them
disappears or a required set changes.

## Change policy

- **Additive, optional fields:** allowed in v1 without a version bump. Readers must
  treat them as possibly missing, because older runs don't have them.
  - Example: `settings.ground_truth`, added in M7. Runs before M7 lack it, and the
    report falls back to `ipopt-watertap`.
  - Example: `verification.max_scaled_residual`, added in M6.
  - M11 additions: `environment.os` (`linux` / `macos` / `windows`; older runs are read
    from `environment.platform`), the track value `cold`, `case_info.start` value
    `cold`, and `case_info.reset_vars` (cold cases: free variables reset to their
    pre-initialization value). Enum values only widen, so every older file still validates.
- **Everything else** bumps the version. That covers removing, renaming or retyping a
  field, adding a required field, and changing what a field means. The steps:
  1. Increase `RESULTS_SCHEMA_VERSION` in `runner.py`, `CURRENT` in `migrate.py`, and
     the schema's `schema_version` const.
  2. Add a function to `migrate._STEPS` that upgrades a version N-1 results dict to N in
     place.
  3. Add a test with a version N-1 fixture, upgraded and then read by the report.
  4. Freeze the new surface as `results.vN.frozen.json`.
  5. Say so in the pull request. Stored runs stay as they were written; they are
     upgraded when read.

Every reader of stored results goes through `migrate.migrate_results`: the report
(`report/data.load_results`) and the history (`versions.load_history`). A file newer
than the code raises a clear error rather than being misread.

## Reproducing a past run

A month's OS folder on the `data` branch (`results/YYYY-MM/<os>/`) has everything needed:
- `environment.json`: the benchmarker commit (`git_sha`), the tracked package versions,
  and the Ipopt and Pounce executables;
- `pip-freeze/<problem>.txt`: the full environment of each problem's CI job;
- `results.json`: under `settings`, the problems, solvers and limits;
- `logs.tar.gz`: every case's solver log and cached state.

To reproduce one problem:

```bash
git checkout <git_sha from environment.json>
python -m venv .venv && . .venv/bin/activate
pip install -r pip-freeze/<problem>.txt     # exact versions from that run
pip install -e . --no-deps
idaes get-extensions --distro ubuntu2404    # the binaries CI used on Linux (plain `idaes get-extensions` on macOS / Windows)
pse-bench run --problems <problem> --solvers <solvers from settings>
```

Wall times won't match, because hosted runners vary. Verified status and iteration
counts should match on the same platform, except near feasibility limits, where results
are not always reproducible.
