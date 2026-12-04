"""Merge benchmark shards (one CI job per problem) into one run (PLAN.md M5).

Each shard is a ``pse-bench run`` output directory, holding ``results.json`` plus its
``cases/`` and ``state/`` folders. The merged directory has the same layout, so log
paths stay valid.

* **Missing shards.** A shard whose job failed or timed out still appears: every
  expected (track, step, solver) case of its problem is recorded as ``crash``, with
  ``error`` saying the shard is missing. Nothing disappears silently.
* **Environment.** Taken from the first shard. ``environment.shards`` lists each
  shard's packages and platform, and ``environment.consistent`` says whether every
  shard ran the same package versions.
* **One OS per run.** Results from different operating systems are never pooled
  (PLAN.md M11): each OS is merged into its own run, and shards from more than one
  OS are refused.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from pse_nlp_benchmarker.environment import run_os
from pse_nlp_benchmarker.problems.config import load_problem
from pse_nlp_benchmarker.runner import _ordered_solvers, _safe, score_group, validate_results
from pse_nlp_benchmarker.worker import base_result


def _load(shard: Path) -> dict | None:
    f = shard / "results.json"
    if not f.is_file():
        return None
    with open(f, encoding="utf-8") as fh:
        return json.load(fh)


def missing_cases(problem: str, solvers: list[str], tracks: list[str], steps: list[str], reason: str) -> list[dict]:
    try:
        cfg = load_problem(problem)
        wanted = [(t, s) for (t, s) in cfg.cases() if t in tracks and s in steps]
        gt = cfg.ground_truth
    except Exception:  # unknown/invalid config: one placeholder per solver
        wanted, gt = [("square", "base")], "ipopt-watertap"
    out = []
    for track, step in wanted:
        group = []
        for solver in _ordered_solvers(solvers, gt):
            spec = {"case_id": f"{problem}/{track}/{step}/{solver}", "problem": problem, "track": track,
                    "step": step, "solver": solver}
            r = base_result(spec)
            r.update(status="crash", error=reason, worker_output_path=None)
            group.append(r)
        score_group(group, 1e-4, step=step, ground_truth=gt)
        out.extend(group)
    return out


def merge_shards(shard_dirs: list[str | os.PathLike], out_dir: str | os.PathLike,
                 expected_problems: list[str] | None = None, run_id: str | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaded = []
    for d in map(Path, shard_dirs):
        res = _load(d)
        if res is not None:
            loaded.append((d, res))
    if not loaded:
        raise SystemExit("no shard results found")

    systems = {d.name: run_os(res) for d, res in loaded}
    if len(set(systems.values())) > 1:
        raise SystemExit(f"shards come from more than one OS (merge each OS separately): {systems}")

    first = loaded[0][1]
    settings = dict(first["settings"])
    solvers = settings["solvers"]
    for d, res in loaded[1:]:
        if res["settings"]["solvers"] != solvers:
            raise SystemExit(f"shard {d} ran a different solver list: {res['settings']['solvers']} != {solvers}")

    cases, problems_seen, shard_envs = [], [], []
    ground_truths: dict[str, str] = {}
    for d, res in loaded:
        cases.extend(res["cases"])
        ground_truths.update(res["settings"].get("ground_truth") or {})
        problems_seen.extend(p for p in res["settings"]["problems"] if p not in problems_seen)
        env = res["environment"]
        shard_envs.append({"shard": d.name, "problems": res["settings"]["problems"], "packages": env.get("packages"),
                           "platform": env.get("platform"), "captured_at": env.get("captured_at")})
        for sub in ("cases", "state"):
            if (d / sub).is_dir():
                shutil.copytree(d / sub, out / sub, dirs_exist_ok=True)
        if (d / "pip-freeze.txt").is_file():
            (out / "pip-freeze").mkdir(exist_ok=True)
            shutil.copyfile(d / "pip-freeze.txt", out / "pip-freeze" / f"{_safe(d.name)}.txt")

    expected = list(expected_problems or problems_seen)
    for p in expected:
        if p not in problems_seen:
            cases.extend(missing_cases(p, solvers, settings["tracks"], settings.get("steps", ["base"]),
                                       f"shard for {p} produced no results (job failed, timed out, or was cancelled)"))

    env = dict(first["environment"])
    env["shards"] = shard_envs
    env["consistent"] = all(s["packages"] == shard_envs[0]["packages"] for s in shard_envs)
    settings["problems"] = expected + [p for p in problems_seen if p not in expected]
    for p in settings["problems"]:
        if p not in ground_truths:
            try:
                ground_truths[p] = load_problem(p).ground_truth
            except Exception:  # a config removed since: the default
                ground_truths[p] = "ipopt-watertap"
    settings["ground_truth"] = ground_truths
    starts = sorted(res["started_at"] for _, res in loaded)
    ends = sorted(res["finished_at"] for _, res in loaded)
    merged = {
        "schema_version": first["schema_version"],
        "run_id": run_id or first["run_id"],
        "started_at": starts[0],
        "finished_at": ends[-1],
        "settings": settings,
        "environment": env,
        "cases": cases,
    }
    validate_results(merged)
    tmp = out / "results.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, default=str)
    os.replace(tmp, out / "results.json")
    with open(out / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, default=str)
    return merged
