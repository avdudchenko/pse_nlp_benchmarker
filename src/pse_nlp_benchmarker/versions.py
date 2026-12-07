"""Version tracking and change detection between benchmark runs.

* ``version_diff(old_env, new_env)``: tracked packages, solver executables, Python, and
  the benchmarker's own commit that changed, old -> new.
* ``result_diff(old, new)``: per-case changes between two results files. A case has
  changed when it

  - flips its verified-solved status (``solved`` / ``lost``), or
  - changes its iteration count by more than ``iter_rtol`` (10%) while verified in
    both runs (``iterations``).

  ``solver_counts`` lists each solver's verified-solved count per track in both runs,
  over the cases both runs have (so new problems or solvers don't count as changes);
  flips inside a (solver, track) whose count changed are marked ``in_count_change``.
  Cases present in only one run are ``added`` / ``removed``: new problems or solvers,
  not changes in behavior.
* Each changed case is **tagged** with the version changes that could explain it: the
  packages and executables its solver and its problem's package depend on
  (``relevant_versions``), plus the benchmarker's own code. An empty tag means no
  tracked dependency changed, so the change is likely run-to-run noise (results near
  feasibility limits are not always reproducible).
* ``load_history(dir, os_id=...)``: earlier runs of one OS from the ``data`` branch layout
  ``results/YYYY-MM/<os>/results.json``, oldest first. Months from before M11 have a
  single ``results/YYYY-MM/results.json``, read as the OS it records (Linux, in CI).
  Runs are only ever compared with earlier runs of the same OS.
* ``trends(runs)``: verified-solved counts per solver per run over the initialized
  tracks (cold starts are reported apart), and the version changes between
  consecutive runs (markers on the trend chart).
* ``issue_markdown(changes)``: the body of the "results changed" GitHub issue.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from pse_nlp_benchmarker.migrate import SchemaVersionError, migrate_results
from pse_nlp_benchmarker.report.data import counted

ITER_RTOL = 0.10

# dependencies that can change a case's result, by solver family prefix and by package
_SOLVER_DEPS = (
    ("ipopt-watertap", ("pyomo", "idaes-pse", "watertap", "watertap-solvers", "exe:ipopt")),
    ("ipopt-idaes", ("pyomo", "idaes-pse", "exe:ipopt")),
    ("ipopt_v2", ("pyomo", "idaes-pse", "exe:ipopt")),
    ("pounce", ("pyomo", "idaes-pse", "pounce-solver", "pyomo-pounce", "exe:pounce")),
    ("uno", ("pyomo", "unopy")),
)
_COMMON_DEPS = ("numpy", "scipy", "python", "benchmarker")
_PACKAGE_DEPS = {"watertap": ("watertap", "idaes-pse", "pyomo"), "prommis": ("prommis", "idaes-pse", "pyomo"),
                 "idaes": ("idaes-examples", "idaes-pse", "pyomo")}


# ------------------------------------------------------------------------ versions
def _flat_env(env: dict | None) -> dict[str, str | None]:
    """name -> version string for everything tracked in an environment.json."""
    env = env or {}
    out: dict[str, str | None] = {}
    for k, v in (env.get("packages") or {}).items():
        out[k] = v
    exe = env.get("executables") or {}
    ipopt = exe.get("ipopt") or {}
    if ipopt or "ipopt" in exe:
        out["exe:ipopt"] = ipopt.get("version_output")
    pounce = exe.get("pounce") or {}
    if pounce or "pounce" in exe:
        out["exe:pounce"] = pounce.get("resolved_build_id")
    if "python" in env:
        out["python"] = env.get("python")
    sha = env.get("git_sha")
    if sha:
        out["benchmarker"] = sha[:12] + ("-dirty" if sha.endswith("-dirty") else "")
    return out


def _display(name: str) -> str:
    if name == "exe:ipopt":
        return "Ipopt executable"
    if name == "exe:pounce":
        return "Pounce executable (build id)"
    if name == "benchmarker":
        return "benchmarker code (git)"
    return name


def version_diff(old_env: dict | None, new_env: dict | None) -> list[dict]:
    """Tracked versions that differ between two environments, sorted by name."""
    a, b = _flat_env(old_env), _flat_env(new_env)
    out = []
    for name in sorted(set(a) | set(b)):
        if a.get(name) != b.get(name):
            out.append({"name": name, "label": _display(name), "old": a.get(name), "new": b.get(name)})
    return out


def relevant_versions(solver: str, problem: str) -> set[str]:
    deps = set(_COMMON_DEPS)
    for prefix, names in _SOLVER_DEPS:
        if solver.startswith(prefix):
            deps.update(names)
            break
    deps.update(_PACKAGE_DEPS.get(problem.split(".", 1)[0], ()))
    return deps


# ------------------------------------------------------------------------ results
def _key(c: dict) -> tuple:
    return (c["problem"], c["track"], c["step"], c["solver"])


def _counts(cases) -> dict[tuple, int]:
    out: dict[tuple, int] = defaultdict(int)
    for c in cases:
        if c.get("scored") is not False:
            out[(c["solver"], c["track"])] += bool(c.get("verified_solved"))
    return out


def result_diff(old: dict, new: dict, iter_rtol: float = ITER_RTOL) -> dict:
    """Changes between two results files (see the module docstring)."""
    vdiff = version_diff(old.get("environment"), new.get("environment"))
    changed_names = {v["name"] for v in vdiff}
    a = {_key(c): c for c in old.get("cases", [])}
    b = {_key(c): c for c in new.get("cases", [])}
    common = set(a) & set(b)  # counts over the cases both runs have: coverage changes aren't behavior changes
    ca, cb = _counts(a[k] for k in common), _counts(b[k] for k in common)
    counts = []
    for k in sorted(set(ca) | set(cb)):
        counts.append({"solver": k[0], "track": k[1], "old": ca.get(k, 0), "new": cb.get(k, 0),
                       "delta": cb.get(k, 0) - ca.get(k, 0)})
    count_changed = {(r["solver"], r["track"]) for r in counts if r["delta"]}

    changes = []
    for k in sorted(common):
        o, n = a[k], b[k]
        kind = None
        ov, nv = bool(o.get("verified_solved")), bool(n.get("verified_solved"))
        if ov != nv:
            kind = "solved" if nv else "lost"
        elif ov and nv and o.get("iterations") and n.get("iterations") is not None:
            if abs(n["iterations"] - o["iterations"]) > iter_rtol * o["iterations"]:
                kind = "iterations"
        if kind is None:
            continue
        tags = sorted(relevant_versions(k[3], k[0]) & changed_names)
        changes.append({
            "case_id": n.get("case_id") or "/".join(k), "problem": k[0], "track": k[1], "step": k[2], "solver": k[3],
            "kind": kind, "old_status": o.get("status"), "new_status": n.get("status"),
            "old_iterations": o.get("iterations"), "new_iterations": n.get("iterations"),
            "scored": n.get("scored") is not False and o.get("scored") is not False,
            "in_count_change": kind in ("solved", "lost") and (k[3], k[1]) in count_changed,
            "versions": tags,
        })
    added = sorted("/".join(k) for k in set(b) - set(a))
    removed = sorted("/".join(k) for k in set(a) - set(b))
    return {
        "old_run": {"run_id": old.get("run_id"), "started_at": old.get("started_at")},
        "new_run": {"run_id": new.get("run_id"), "started_at": new.get("started_at")},
        "versions": vdiff,
        "solver_counts": counts,
        "changes": changes,
        "added": added,
        "removed": removed,
        "summary": {
            "solved": sum(c["kind"] == "solved" for c in changes),
            "lost": sum(c["kind"] == "lost" for c in changes),
            "iterations": sum(c["kind"] == "iterations" for c in changes),
            "untagged": sum(not c["versions"] for c in changes),
            "added": len(added), "removed": len(removed),
        },
    }


def has_changes(diff: dict) -> bool:
    """Results changed (flips or count changes); iteration drift alone doesn't count."""
    s = diff["summary"]
    return bool(s["solved"] or s["lost"] or any(r["delta"] for r in diff["solver_counts"]))


# ------------------------------------------------------------------------ history
def run_month(results: dict) -> str | None:
    started = results.get("started_at") or ""
    return started[:7] or None


def load_history(path: str | Path, before: str | None = None, os_id: str | None = "linux") -> list[tuple[str, dict]]:
    """``[(month, results)]`` of one OS, oldest first, only months before ``before``
    (``YYYY-MM``) if given.

    Reads ``<path>/YYYY-MM/<os_id>/results.json`` (or ``<path>/results/...``). A month in
    the pre-M11 layout (``YYYY-MM/results.json``) counts if the OS it records is
    ``os_id``. ``os_id=None`` keeps every OS (for tests and tools that filter themselves).
    """
    from pse_nlp_benchmarker.environment import run_os

    root = Path(path)
    if (root / "results").is_dir() and not any(root.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]")):
        root = root / "results"
    runs = []
    for month_dir in sorted(root.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]")):
        month = month_dir.name
        if before and month >= before:
            continue
        files = sorted(month_dir.glob("*/results.json")) or [month_dir / "results.json"]
        for f in files:
            if not f.is_file():
                continue
            try:
                res = migrate_results(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError, SchemaVersionError):
                continue
            if os_id is None or (run_os(res) or "linux") == os_id:
                runs.append((month, res))
    return runs


def trends(runs: list[tuple[str, dict]]) -> dict:
    """Verified-solved counts per solver over runs, plus version changes per run."""
    months = [m for m, _ in runs]
    solvers: list[str] = []
    for _, r in runs:
        for s in (r.get("settings") or {}).get("solvers", []) + [c["solver"] for c in r.get("cases", [])]:
            if s not in solvers:
                solvers.append(s)
    series = {s: [] for s in solvers}
    rates = {s: [] for s in solvers}
    for _, r in runs:
        cs = [c for c in r.get("cases", []) if counted(c) and c.get("track") != "cold"]
        for s in solvers:
            mine = [c for c in cs if c["solver"] == s]
            n_ok = sum(bool(c.get("verified_solved")) for c in mine)
            series[s].append({"verified": n_ok, "n": len(mine)} if mine else None)
            rates[s].append(n_ok / len(mine) if mine else None)
    markers = []
    for i in range(1, len(runs)):
        vd = version_diff(runs[i - 1][1].get("environment"), runs[i][1].get("environment"))
        if vd:
            markers.append({"index": i, "month": months[i], "versions": vd})
    return {"months": months, "solvers": solvers, "counts": series, "rates": rates, "markers": markers}


# ------------------------------------------------------------------------ issue
def issue_markdown(diff: dict, site_url: str | None = None, max_cases: int = 60) -> str:
    """Body of the "benchmark results changed" issue."""
    s = diff["summary"]
    lines = [f"Benchmark results changed between run `{diff['old_run'].get('run_id')}` and "
             f"`{diff['new_run'].get('run_id')}`.", ""]
    if site_url:
        lines += [f"Site: {site_url} (see *Changes since last run*)", ""]
    lines += [f"- newly solved: **{s['solved']}**, no longer solved: **{s['lost']}**, "
              f"iteration changes > {ITER_RTOL:.0%}: {s['iterations']}",
              f"- changes with no tracked version change (likely run-to-run noise): {s['untagged']}",
              f"- cases added / removed (new or dropped problems or solvers): {s['added']} / {s['removed']}", ""]
    lines += ["## Version changes", ""]
    if diff["versions"]:
        lines += ["| Dependency | Old | New |", "|---|---|---|"]
        lines += [f"| {v['label']} | `{v['old']}` | `{v['new']}` |" for v in diff["versions"]]
    else:
        lines.append("None of the tracked versions changed.")
    moved = [r for r in diff["solver_counts"] if r["delta"]]
    lines += ["", "## Solved-count changes", ""]
    if moved:
        lines += ["| Solver | Track | Old | New | Change |", "|---|---|---|---|---|"]
        lines += [f"| `{r['solver']}` | {r['track']} | {r['old']} | {r['new']} | {r['delta']:+d} |" for r in moved]
    else:
        lines.append("No solver's verified-solved count changed.")
    flips = [c for c in diff["changes"] if c["kind"] in ("solved", "lost")]
    lines += ["", "## Cases that flipped", ""]
    if flips:
        lines += ["| Case | Change | Status | Tagged versions |", "|---|---|---|---|"]
        for c in flips[:max_cases]:
            tag = ", ".join(_display(v) for v in c["versions"]) or "none (noise?)"
            lines.append(f"| `{c['case_id']}` | {c['kind']} | {c['old_status']} → {c['new_status']} | {tag} |")
        if len(flips) > max_cases:
            lines.append(f"| … and {len(flips) - max_cases} more | | | |")
    else:
        lines.append("No case flipped.")
    lines += ["", "_Opened automatically by the benchmark workflow._"]
    return "\n".join(lines) + "\n"
