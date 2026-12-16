"""Report data layer: turn a ``results.json`` into the numbers the site shows.

Everything here is pure Python on the results dict (no Pyomo), so it can be unit
tested on small fixtures.

Definitions:

* **Scored case.** ``scored`` is not False. Cases where the ground truth didn't reach
  a verified solution are excluded from every rate and profile, and listed
  separately.
* **Solved.** ``verified_solved``: the solver's own success claim *and* the
  independent residual check.
* **Solver family and variant.** ``ipopt_v2_presolve`` is family ``ipopt_v2``,
  variant ``presolve``. Colors follow the family, and the variant is a filter, so a
  view never has more than one line per family (the palette rule: at most 8
  categorical hues, never generated). An option variant (``base+tag``, see
  ``sweeps``) is its own family, ``<base family>+tag``, with the base's variant:
  ``ipopt_v2_presolve+bp_1e-8`` is family ``ipopt_v2+bp_1e-8``, variant ``presolve``.
  It sorts right after its base family and takes no palette hue of its own.
* **Performance profile** (Dolan & Moré, 2002). For each scored case p and solver s,
  ``t[p,s]`` is the metric if verified solved, else infinity, and
  ``r[p,s] = t[p,s] / min_s t[p,s]``. Then ``rho_s(tau)`` is the fraction of cases
  with ``r[p,s] <= tau``. Iteration counts use ``max(t, 1)``, so a case fully
  eliminated by presolve (0 iterations) doesn't divide by zero. For time, ratios
  below the tie threshold (default 1.5x) count as 1: on shared CI runners, smaller
  differences are noise.
* **Cold start.** The ``cold`` track (square problem from build + setup only) is kept
  apart: the site's aggregate views use ``Report.subset(INIT_TRACKS)``, and the cold
  page uses ``subset((COLD,))``.
* **One OS per report.** A results file holds one OS's run. Runs on different OSes
  are never pooled; ``os_differences`` lists the cases whose outcome differs between
  OSes, case by case.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

GROUND_TRUTH = "ipopt-watertap"
VARIANTS = ("main", "presolve", "wtscale")
VARIANT_LABELS = {"main": "Main (presolve off)", "presolve": "Linear presolve on", "wtscale": "WaterTAP Jacobian scaling"}
STEP_ORDER = ("base", "small", "medium", "large")
TRACK_ORDER = ("square", "optimize", "cold")
INIT_TRACKS = ("square", "optimize")  # tracks that start from a cached (initialized or solved) state
COLD = "cold"

# family id -> display name, in categorical-slot order (palette slots 1..8, plus virtual slot 9)
FAMILIES = [
    ("ipopt-watertap", "ipopt-watertap"),
    ("ipopt_v2", "Ipopt v2"),
    ("pounce_v2", "Pounce v2"),
    ("uno_ipopt", "Uno, Ipopt-like preset"),
    ("uno_filtersqp", "Uno, filterSQP-like preset"),
    ("ipopt_v2_ma57", "Ipopt v2, MA57"),
    ("ipopt_v2_ma97", "Ipopt v2, MA97"),
    ("ipopt_v2_mumps", "Ipopt v2, MUMPS"),
    # slot 9 is virtual: slot 1's color (both are a package's default legacy Ipopt), a star
    # marker and a dashed line, so it needs no 9th hue (style.css .s9, svg.SHAPES)
    ("ipopt-idaes", "Ipopt-IDAES (IDAES default)"),
]
# display order in tables, bars and pages (independent of the color slots)
FAMILY_ORDER = ("ipopt-idaes", "ipopt-watertap", "ipopt_v2", "ipopt_v2_ma57", "ipopt_v2_ma97",
                "ipopt_v2_mumps", "pounce_v2", "uno_ipopt", "uno_filtersqp")


def solver_sort_key(solver: str) -> tuple:
    """Sort key: family in FAMILY_ORDER (unknown families after, by name), then main,
    presolve, wtscale."""
    fam, var = family_and_variant(solver)
    base_fam = fam.split("+", 1)[0]
    i = FAMILY_ORDER.index(base_fam) if base_fam in FAMILY_ORDER else len(FAMILY_ORDER)
    return (i, base_fam, fam != base_fam, fam, VARIANTS.index(var) if var in VARIANTS else len(VARIANTS), solver)


MAX_SLOTS = 8  # real palette hues; families beyond FAMILIES share slot 0

FAILED_STATUSES = {"infeasible", "max_iter", "time_limit", "restoration_failed", "solver_error", "crash"}
SETUP_STATUSES = {"build_failed", "state_failed", "config_failed"}


def package_of(problem: str) -> str:
    return problem.split(".", 1)[0]


PACKAGE_LABELS = {"watertap": "WaterTAP", "prommis": "PrOMMiS", "idaes": "IDAES"}


def package_label(package: str) -> str:
    return PACKAGE_LABELS.get(package, package)


def family_and_variant(solver: str) -> tuple[str, str]:
    base, _, tag = solver.partition("+")
    fam, var = base, "main"
    for suffix, variant in (("_presolve", "presolve"), ("_wtscale", "wtscale")):
        if base.endswith(suffix):
            fam, var = base[: -len(suffix)], variant
            break
    return (f"{fam}+{tag}" if tag else fam), var


def solver_id(family: str, variant: str) -> str:
    """Inverse of ``family_and_variant``: ``("ipopt_v2+bp_1e-8", "presolve")`` ->
    ``"ipopt_v2_presolve+bp_1e-8"``."""
    fam, _, tag = family.partition("+")
    sid = fam if variant == "main" else f"{fam}_{variant}"
    return f"{sid}+{tag}" if tag else sid


def family_slots(solvers) -> dict[str, int]:
    """Family -> categorical slot (1-based), fixed by FAMILIES order; unknown families
    take the next free slots; beyond 8 they share slot 0 ("other", neutral)."""
    slots = {fam: i + 1 for i, (fam, _) in enumerate(FAMILIES)}
    nxt = len(slots) + 1
    for s in solvers:
        fam, _ = family_and_variant(s)
        if fam not in slots:
            slots[fam] = nxt if nxt <= MAX_SLOTS else 0
            nxt += 1
    return slots


def family_label(fam: str) -> str:
    base, _, tag = fam.partition("+")
    label = dict(FAMILIES).get(base, base)
    return f"{label} +{tag}" if tag else label


def counted(c: dict) -> bool:
    """Whether a case counts in the aggregates: scored, and the solver was installed.
    A solver with no wheel on an OS reports ``solver_unavailable``; that is not a failure."""
    return c.get("scored") is not False and c.get("status") != "solver_unavailable"


def cell_state(c: dict) -> str:
    """Matrix cell category: verified / unverified (claimed success, failed the check) /
    failed / setup (build/state/config) / unscored / unavailable."""
    if c.get("status") == "solver_unavailable":
        return "unavailable"
    if c.get("status") in SETUP_STATUSES:
        return "setup"
    if c.get("scored") is False:
        return "unscored"
    if c.get("verified_solved"):
        return "verified"
    if c.get("status") in ("optimal", "acceptable"):
        return "unverified"
    return "failed"


@dataclass
class Report:
    results: dict
    source: str | None = None
    tracks: tuple | None = None  # keep only these tracks' cases (None: every case)
    cases: list = field(init=False)

    def __post_init__(self):
        cases = self.results.get("cases", [])
        self.cases = cases if self.tracks is None else [c for c in cases if c["track"] in self.tracks]

    def subset(self, tracks) -> "Report":
        """The same run restricted to some tracks (``results`` is shared, not copied)."""
        return Report(self.results, self.source, tuple(tracks))

    @property
    def os(self) -> str:
        from pse_nlp_benchmarker.environment import run_os

        return run_os(self.results) or "linux"

    # ---------------------------------------------------------------- basics
    @property
    def solvers(self) -> list[str]:
        seen = []
        for s in self.results.get("settings", {}).get("solvers", []) + [c["solver"] for c in self.cases]:
            if s not in seen:
                seen.append(s)
        return seen

    @property
    def problems(self) -> list[str]:
        seen = []
        for c in self.cases:
            if c["problem"] not in seen:
                seen.append(c["problem"])
        return seen

    def ground_truth(self, problem: str) -> str:
        """The problem's ground-truth solver (results before M7 have ipopt-watertap only)."""
        return (self.results.get("settings", {}).get("ground_truth") or {}).get(problem, GROUND_TRUTH)

    @property
    def packages(self) -> list[str]:
        """Flowsheet packages in this run (the problem id prefix: watertap, prommis, ...)."""
        return list(dict.fromkeys(package_of(p) for p in self.problems))

    def case_keys(self) -> list[tuple[str, str, str]]:
        keys = []
        for c in self.cases:
            k = (c["problem"], c["track"], c["step"])
            if k not in keys:
                keys.append(k)
        order = {p: i for i, p in enumerate(self.problems)}
        return sorted(keys, key=lambda k: (order[k[0]], TRACK_ORDER.index(k[1]) if k[1] in TRACK_ORDER else 9,
                                           STEP_ORDER.index(k[2]) if k[2] in STEP_ORDER else 9))

    def by_key(self) -> dict:
        out = defaultdict(dict)
        for c in self.cases:
            out[(c["problem"], c["track"], c["step"])][c["solver"]] = c
        return out

    def scored(self, solver: str | None = None) -> list[dict]:
        return [c for c in self.cases if counted(c) and (solver is None or c["solver"] == solver)]

    def unscored_keys(self) -> list[tuple]:
        return [k for k in self.case_keys() if any(c.get("scored") is False for c in self.by_key()[k].values())]

    def variant_solvers(self, variant: str) -> list[str]:
        """Solvers shown for a variant: the ground truth plus each family's variant."""
        out = []
        for s in self.solvers:
            fam, var = family_and_variant(s)
            if s == GROUND_TRUTH or var == variant:
                out.append(s)
        return out

    # ---------------------------------------------------------------- tables
    def solved_summary(self, package: str | None = None) -> list[dict]:
        """Per-solver verified-solved counts over scored cases (of one package, if given)."""
        rows = []
        for s in self.solvers:
            cs = [c for c in self.scored(s) if package is None or package_of(c["problem"]) == package]
            n_ok = sum(c["verified_solved"] for c in cs)
            claimed_bad = sum(cell_state(c) == "unverified" for c in cs)
            statuses = Counter(c["status"] for c in cs if not c["verified_solved"])
            fam, var = family_and_variant(s)
            rows.append({
                "solver": s, "family": fam, "variant": var, "n": len(cs), "verified": n_ok,
                "rate": n_ok / len(cs) if cs else None, "claimed_but_unverified": claimed_bad,
                "failures": dict(statuses.most_common()),
                "median_iterations": _median([c["iterations"] for c in cs if c["verified_solved"]]),
                "unavailable": sum(c.get("status") == "solver_unavailable" for c in self.cases if c["solver"] == s),
            })
        return rows

    def step_robustness(self, variant: str, track: str | None = None) -> dict[str, list]:
        """solver -> [verified rate at base/small/medium/large] (None where no cases)."""
        out = {}
        for s in self.variant_solvers(variant):
            rates = []
            for step in STEP_ORDER:
                cs = [c for c in self.scored(s) if c["step"] == step and (track is None or c["track"] == track)]
                rates.append(sum(c["verified_solved"] for c in cs) / len(cs) if cs else None)
            out[s] = rates
        return out

    def profile(self, solvers: list[str], metric: str = "iterations", tie: float = 1.0,
                package: str | None = None) -> dict:
        """Performance profile over the scored cases (of one package, if given)."""
        unscored = set(self.unscored_keys())
        keys = [k for k in self.case_keys() if k not in unscored and (package is None or package_of(k[0]) == package)]
        bk = self.by_key()
        ratios = {s: [] for s in solvers}
        n_cases = 0
        for k in keys:
            row = bk[k]
            t = {}
            for s in solvers:
                c = row.get(s)
                if c is None or not counted(c):
                    continue
                v = c.get("iterations") if metric == "iterations" else c.get("wall_time_s")
                t[s] = (max(float(v), 1.0) if metric == "iterations" else max(float(v), 1e-6)) \
                    if c.get("verified_solved") and v is not None else math.inf
            if not t:
                continue
            best = min(t.values())
            n_cases += 1
            for s in solvers:
                if s not in t:
                    ratios[s].append(None)  # not run on this case
                    continue
                if math.isinf(best) or math.isinf(t[s]):
                    ratios[s].append(math.inf)
                else:
                    r = t[s] / best
                    ratios[s].append(1.0 if r < tie else r)
        finite = [r for rs in ratios.values() for r in rs if r is not None and math.isfinite(r)]
        tau_max = max([2.0] + finite) * 1.25
        series = {}
        for s, rs in ratios.items():
            vals = [r for r in rs if r is not None]
            if not vals:
                continue
            n = len(vals)
            pts = sorted(r for r in vals if math.isfinite(r))
            steps, count = [(1.0, 0.0)], 0
            for r in pts:
                count += 1
                steps.append((r, count / n))
            series[s] = {"n": n, "solved": len(pts), "points": _collapse(steps),
                         "rho_at_1": sum(1 for r in pts if r <= 1.0 + 1e-12) / n}
        return {"metric": metric, "tie": tie, "n_cases": n_cases, "tau_max": tau_max, "series": series}

    def pair_effect(self, family: str, variant: str) -> dict | None:
        """Paired comparison of a family's variant vs its main config on the same cases."""
        base, other = solver_id(family, "main"), solver_id(family, variant)
        if base not in self.solvers or other not in self.solvers:
            return None
        bk = self.by_key()
        both = only_base = only_other = neither = 0
        ratios = []
        for k in self.case_keys():
            a, b = bk[k].get(base), bk[k].get(other)
            if a is None or b is None or not counted(a) or not counted(b):
                continue
            va, vb = a["verified_solved"], b["verified_solved"]
            if va and vb:
                both += 1
                if a["iterations"] is not None and b["iterations"] is not None:
                    ratios.append(max(b["iterations"], 1) / max(a["iterations"], 1))
            elif va:
                only_base += 1
            elif vb:
                only_other += 1
            else:
                neither += 1
        return {"family": family, "variant": variant, "both": both, "only_main": only_base,
                "only_variant": only_other, "neither": neither,
                "median_iteration_ratio": _median(ratios),
                "fewer_iterations": sum(r < 1 for r in ratios), "more_iterations": sum(r > 1 for r in ratios),
                "same_iterations": sum(r == 1 for r in ratios)}

    def hard_keys(self) -> list[tuple]:
        """Step cases the ground truth fails directly but that are feasible (continuation
        or another solver): the cases the benchmark is looking for better solvers on."""
        out = []
        for k, row in self.by_key().items():
            if k[2] == "base":
                continue
            feas = next((c.get("feasibility") for c in row.values() if c.get("feasibility")), None) or {}
            if feas.get("evidence") and not feas.get("ground_truth_direct"):
                out.append(k)
        order = {k: i for i, k in enumerate(self.case_keys())}
        return sorted(out, key=lambda k: order.get(k, 0))

    def hard_summary(self) -> list[dict]:
        keys = self.hard_keys()
        bk = self.by_key()
        rows = []
        for s in self.solvers:
            # a solver is not scored on the hard cases of problems it is the ground truth for
            mine = [k for k in keys if self.ground_truth(k[0]) != s and bk[k].get(s) is not None and counted(bk[k][s])]
            if not mine:
                continue
            solved = [k for k in mine if bk[k].get(s, {}).get("verified_solved")]
            agree = [k for k in solved if (bk[k][s].get("agreement") or {}).get("agrees") is not False]
            rows.append({"solver": s, "n": len(mine), "solved": len(solved), "agrees": len(agree),
                         "rate": len(solved) / len(mine) if mine else None})
        return sorted(rows, key=lambda r: (-(r["solved"]), r["solver"]))

    def retries(self) -> list[dict]:
        out = []
        for c in self.cases:
            r = c.get("retries") or {}
            if r.get("count"):
                out.append({"case": c, "count": r["count"], "strategies": r.get("strategies", []),
                            "promoted": r.get("promoted"), "per_attempt": r.get("iterations_per_attempt", [])})
        return out

    def retry_summary(self) -> list[dict]:
        rows = []
        for s in self.solvers:
            if not s.startswith("pounce"):
                continue
            cs = self.scored(s)
            with_retry = [c for c in cs if (c.get("retries") or {}).get("count")]
            first_attempt = sum(c["verified_solved"] and not (c.get("retries") or {}).get("count") for c in cs)
            extra = [sum(c["retries"]["iterations_per_attempt"][:-1]) for c in with_retry
                     if len(c["retries"].get("iterations_per_attempt", [])) > 1]
            rows.append({"solver": s, "n": len(cs), "verified": sum(c["verified_solved"] for c in cs),
                         "first_attempt_verified": first_attempt, "with_retries": len(with_retry),
                         "promoted": sum(bool(c["retries"].get("promoted")) for c in with_retry),
                         "extra_iterations": sum(extra),
                         "strategies": dict(Counter(st for c in with_retry for st in c["retries"].get("strategies", [])))})
        return rows


def os_differences(reports: dict, iter_ratio: float = 2.0, iter_min_delta: int = 5) -> dict:
    """Cases whose outcome differs between OS runs (``{os: Report}``), case by case.

    For every (problem, track, step, solver) run on at least two OSes (a solver
    unavailable on an OS doesn't count as run there):

    * ``solved`` differs: verified on some OSes, not on others;
    * ``iterations`` differ: verified everywhere, and the largest count is at least
      ``iter_ratio`` times the smallest and ``iter_min_delta`` more.

    Each OS's run is scored against its own ground truth; ``scored_differs`` marks
    cases scored on some OSes only. ``per_solver`` counts, per solver, the cases run on
    more than one OS, those with the same outcome everywhere, and per OS the cases
    solved only there or failed only there. Nothing is pooled across OSes.
    """
    oses = [o for o in _os_order(reports)]
    cells: dict[tuple, dict] = defaultdict(dict)
    unavailable: dict[str, set] = defaultdict(set)
    for o in oses:
        for c in reports[o].cases:
            if c.get("status") == "solver_unavailable":
                unavailable[c["solver"]].add(o)
                continue
            cells[(c["problem"], c["track"], c["step"], c["solver"])][o] = c
    rows, per_solver = [], {}
    for k, by_os in cells.items():
        if len(by_os) < 2:
            continue
        ps = per_solver.setdefault(k[3], {"n": 0, "same": 0, "only_solved": Counter(), "only_failed": Counter()})
        ps["n"] += 1
        solved = {o: bool(c.get("verified_solved")) for o, c in by_os.items()}
        kind = None
        if len(set(solved.values())) > 1:
            kind = "solved"
            yes = [o for o, v in solved.items() if v]
            no = [o for o, v in solved.items() if not v]
            if len(yes) == 1:
                ps["only_solved"][yes[0]] += 1
            if len(no) == 1:
                ps["only_failed"][no[0]] += 1
        else:
            its = [c.get("iterations") for c in by_os.values()]
            if all(solved.values()) and all(i is not None for i in its):
                lo, hi = max(min(its), 1), max(its)
                if hi >= iter_ratio * lo and hi - lo >= iter_min_delta:
                    kind = "iterations"
        if kind is None:
            ps["same"] += 1
            continue
        scored = {o: c.get("scored") is not False for o, c in by_os.items()}
        rows.append({"key": k, "kind": kind, "cases": by_os, "scored_differs": len(set(scored.values())) > 1})
    order = {"solved": 0, "iterations": 1}
    track_i = {t: i for i, t in enumerate(TRACK_ORDER)}
    step_i = {s: i for i, s in enumerate(STEP_ORDER)}
    rows.sort(key=lambda r: (order[r["kind"]], r["key"][0], track_i.get(r["key"][1], 9), step_i.get(r["key"][2], 9),
                             solver_sort_key(r["key"][3])))
    return {"oses": oses, "rows": rows, "per_solver": per_solver,
            "unavailable": {s: sorted(v, key=_os_index) for s, v in unavailable.items()}}


def _os_index(o: str) -> int:
    from pse_nlp_benchmarker.environment import OS_ORDER

    return OS_ORDER.index(o) if o in OS_ORDER else len(OS_ORDER)


def _os_order(oses) -> list[str]:
    return sorted(oses, key=lambda o: (_os_index(o), o))


def _collapse(steps):
    """Keep the last rho for each tau (step function breakpoints)."""
    out = []
    for tau, rho in steps:
        if out and abs(out[-1][0] - tau) < 1e-12:
            out[-1] = (tau, rho)
        else:
            out.append((tau, rho))
    return [[round(t, 6), round(r, 6)] for t, r in out]


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def load_sweep_runs(root: str | Path | None) -> dict:
    """Stored sweep runs: ``{sweep: {stage: {os: Report}}}``.

    Reads ``<root>/<sweep>/<stage>/<os>/results.json`` (the data branch's
    ``results/sweeps/``). Each stage keeps only its latest run per OS. Missing root: {}.
    """
    out: dict = {}
    if root is None or not Path(root).is_dir():
        return out
    for path in sorted(Path(root).glob("*/*/*/results.json")):
        os_dir, stage_dir, sweep_dir = path.parent, path.parent.parent, path.parent.parent.parent
        out.setdefault(sweep_dir.name, {}).setdefault(stage_dir.name, {})[os_dir.name] = load_results(path)
    return out


def load_results(path: str | Path) -> Report:
    p = Path(path)
    if p.is_dir():
        p = p / "results.json"
    from pse_nlp_benchmarker.migrate import migrate_results

    with open(p, encoding="utf-8") as f:
        return Report(migrate_results(json.load(f)), source=str(p))
