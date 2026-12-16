"""Phase 0: choose a sweep's screening set from runs that already exist.

Evidence is collected over the base solvers' cases in one or more runs (one per OS):

* **moved**: a base case (square or optimize, step ``base``) whose start the bound push
  moved. Runs that record ``start_point`` use its ``push_moved`` (iteration-0
  infeasibility far above the start's own residual). Older runs have only the solver
  log, so any iteration-0 primal infeasibility above ``diagnostics.PUSH_INF_PR`` counts.
  That is an upper bound: a start that wasn't converged to begin with counts too (on
  watertap.oaro square/base the initialized state's own residual is about 1e3).
* **failures**: scored square or optimize cases a base solver doesn't solve. Cold-start
  failures are listed apart; every sweep runs the cold track anyway, as its regression
  check.

The 2026-12 runs showed that the push moves the start on almost every problem (33 of
37), usually at little cost. So the bound-push set (``push``) keeps the problems where
the move costs something: a moved case is unsolved, the median moved case needs at least
``costly_iterations`` iterations, or the problem has failures on the initialized tracks.
The ``failures`` set (problems with failures on the initialized tracks) screens the
other sweeps.

Logs are read from the run directory (``log_path`` is relative to it), so point it at a
directory with the logs extracted (``pse-bench latest`` does that).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from pse_nlp_benchmarker.diagnostics import PUSH_INF_PR
from pse_nlp_benchmarker.solvers.ipopt_log import read_ipopt_log

BASE_STEP_TRACKS = ("square", "optimize")
COSTLY_ITERATIONS = 100


def _load(run: str | Path) -> tuple[dict, Path]:
    p = Path(run)
    path = p / "results.json" if p.is_dir() else p
    from pse_nlp_benchmarker.migrate import migrate_results

    return migrate_results(json.loads(path.read_text(encoding="utf-8"))), path.parent


def initial_inf_pr(case: dict, run_dir: Path) -> tuple[float | None, str]:
    """``(iteration-0 inf_pr, source)``: from ``start_point`` if recorded, else the log."""
    sp = case.get("start_point") or {}
    if sp.get("initial_inf_pr") is not None:
        return sp["initial_inf_pr"], "start_point"
    if case.get("log_path") and (run_dir / case["log_path"]).is_file():
        return read_ipopt_log(run_dir / case["log_path"]).initial_inf_pr, "log"
    return None, "missing"


def screen_candidates(runs: list[str | Path], solvers: list[str], threshold: float = PUSH_INF_PR,
                      costly_iterations: int = COSTLY_ITERATIONS) -> dict:
    """Per problem, the evidence; plus the ``push`` and ``failures`` screening sets."""
    problems: dict[str, dict] = {}
    for run in runs:
        results, run_dir = _load(run)
        os_id = (results.get("environment") or {}).get("os") or "linux"
        for c in results.get("cases", []):
            if c["solver"] not in solvers:
                continue
            p = problems.setdefault(c["problem"], {"moved": [], "failures": [], "cold_failures": []})
            label = f"{os_id}:{c['track']}/{c['step']}/{c['solver']}"
            if c["track"] in BASE_STEP_TRACKS and c["step"] == "base":
                sp = c.get("start_point") or {}
                inf_pr, src = initial_inf_pr(c, run_dir)
                moved = sp.get("push_moved") if src == "start_point" else (
                    None if inf_pr is None else inf_pr > threshold)
                if moved:
                    p["moved"].append({"case": label, "initial_inf_pr": inf_pr, "source": src,
                                       "verified": bool(c.get("verified_solved")), "iterations": c.get("iterations")})
            if c.get("scored") is not False and c.get("status") != "solver_unavailable" and not c.get("verified_solved"):
                key = "cold_failures" if c["track"] == "cold" else "failures"
                p[key].append({"case": label, "status": c.get("status")})
    for d in problems.values():
        its = [e["iterations"] or 0 for e in d["moved"]]
        d["moved_median_iterations"] = statistics.median(its) if its else None
        d["moved_unsolved"] = sum(not e["verified"] for e in d["moved"])
        d["push_costly"] = bool(d["moved"]) and (
            d["moved_unsolved"] > 0 or (d["moved_median_iterations"] or 0) >= costly_iterations or bool(d["failures"]))
    return {
        "solvers": solvers,
        "threshold": threshold,
        "costly_iterations": costly_iterations,
        "problems": problems,
        "moved": sorted(p for p, d in problems.items() if d["moved"]),
        "push": sorted(p for p, d in problems.items() if d["push_costly"]),
        "failures": sorted(p for p, d in problems.items() if d["failures"]),
        "cold_failures": sorted(p for p, d in problems.items() if d["cold_failures"]),
    }


def summary_lines(cand: dict) -> list[str]:
    """A plain-text table of the evidence, for the terminal."""
    out = [f"{'problem':34s} {'moved':>5s} {'med.it':>6s} {'unsolved':>8s} {'fail':>4s} {'cold':>4s}  sets"]
    for p, d in sorted(cand["problems"].items()):
        sets = [s for s in ("push", "failures") if p in cand[s]]
        med = d["moved_median_iterations"]
        out.append(f"{p:34s} {len(d['moved']):5d} {('-' if med is None else f'{med:g}'):>6s} {d['moved_unsolved']:8d} "
                   f"{len(d['failures']):4d} {len(d['cold_failures']):4d}  {', '.join(sets)}")
    out.append(f"push ({len(cand['push'])}): {', '.join(cand['push'])}")
    out.append(f"failures ({len(cand['failures'])}): {', '.join(cand['failures'])}")
    return out
