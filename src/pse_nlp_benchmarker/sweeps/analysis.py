"""Compare option variants with their base config, rank them, and apply the promotion rule.

Pure Python on results dicts (no Pyomo), shared by ``pse-bench sweep`` and the report.

**Paired comparison.** A variant ``B+T`` and its base ``B`` are compared case by case
(same problem, track and step, both counted: scored and the solver installed). Square
and optimize cases ("initialized") and cold cases are counted apart:

* ``gained``: the variant reached a verified solution, the base did not;
* ``lost``: the reverse; ``both`` / ``neither`` as named;
* iteration ratio (variant / base) over cases both solved: geometric mean and median;
* ``new_disagreements``: verified variant solutions that differ from the reference
  (``agreement.agrees`` false) where the base's solution didn't;
* ``push_moved``: cases whose start the bound push moved (``diagnostics``), base vs
  variant.

**Promotion rule** (``passes_rule``), per OS: on the initialized tracks the variant
gains at least one case and loses none; no new disagreements on any track; and no net
loss on cold starts (gained >= lost). A variant is promoted when it passes on every OS
(``verdict``).
"""

from __future__ import annotations

import math
import statistics

from . import split_id

INIT_TRACKS = ("square", "optimize")
COLD = "cold"
ALL_OSES = ("linux", "macos", "windows")


def _counted(c: dict) -> bool:
    return c.get("scored") is not False and c.get("status") != "solver_unavailable"


def _disagrees(c: dict) -> bool:
    return bool(c.get("verified_solved")) and (c.get("agreement") or {}).get("agrees") is False


def _blank() -> dict:
    return {"n": 0, "both": 0, "gained": 0, "lost": 0, "neither": 0, "ratios": [], "new_disagreements": 0,
            "push_moved_base": 0, "push_moved_variant": 0, "gained_cases": [], "lost_cases": []}


def _finish(g: dict) -> dict:
    r = g.pop("ratios")
    g["geomean_iteration_ratio"] = math.exp(sum(math.log(x) for x in r) / len(r)) if r else None
    g["median_iteration_ratio"] = statistics.median(r) if r else None
    g["fewer_iterations"] = sum(x < 1 for x in r)
    g["more_iterations"] = sum(x > 1 for x in r)
    return g


def variant_effect(cases: list[dict], variant: str, base: str | None = None) -> dict:
    """Paired comparison of ``variant`` with its base (default: the id before ``+``)."""
    base = base or split_id(variant)[0]
    rows: dict[tuple, dict] = {}
    for c in cases:
        if c["solver"] in (base, variant):
            rows.setdefault((c["problem"], c["track"], c["step"]), {})[c["solver"]] = c
    groups = {"initialized": _blank(), "cold": _blank()}
    for key, row in sorted(rows.items()):
        a, b = row.get(base), row.get(variant)
        if a is None or b is None or not _counted(a) or not _counted(b):
            continue
        g = groups["cold" if key[1] == COLD else "initialized"]
        g["n"] += 1
        va, vb = bool(a.get("verified_solved")), bool(b.get("verified_solved"))
        case = "/".join(key)
        if va and vb:
            g["both"] += 1
            if a.get("iterations") is not None and b.get("iterations") is not None:
                g["ratios"].append(max(b["iterations"], 1) / max(a["iterations"], 1))
        elif vb:
            g["gained"] += 1
            g["gained_cases"].append(case)
        elif va:
            g["lost"] += 1
            g["lost_cases"].append(case)
        else:
            g["neither"] += 1
        if _disagrees(b) and not _disagrees(a):
            g["new_disagreements"] += 1
        g["push_moved_base"] += bool((a.get("start_point") or {}).get("push_moved"))
        g["push_moved_variant"] += bool((b.get("start_point") or {}).get("push_moved"))
    out = {"variant": variant, "base": base, **{k: _finish(v) for k, v in groups.items()}}
    out["passes_rule"] = passes_rule(out)
    return out


def passes_rule(effect: dict) -> bool:
    """The promotion rule for one OS (see the module docstring)."""
    init, cold = effect["initialized"], effect["cold"]
    return (init["gained"] > 0 and init["lost"] == 0
            and init["new_disagreements"] == 0 and cold["new_disagreements"] == 0
            and cold["gained"] >= cold["lost"])


def rank_key(effect: dict) -> tuple:
    """Screening order: net gain on the initialized tracks, then fewest losses, then
    net gain on cold starts, then fewest new disagreements, then fewer iterations."""
    init, cold = effect["initialized"], effect["cold"]
    ratio = init["geomean_iteration_ratio"]
    return (-(init["gained"] - init["lost"]), init["lost"], -(cold["gained"] - cold["lost"]),
            init["new_disagreements"] + cold["new_disagreements"], ratio if ratio is not None else math.inf)


def variants_in(cases: list[dict]) -> list[str]:
    """Variant ids (``base+tag``) present in a run, whose base is present too."""
    solvers = list(dict.fromkeys(c["solver"] for c in cases))
    return [s for s in solvers if "+" in s and split_id(s)[0] in solvers]


def rank(cases: list[dict], variants: list[str] | None = None) -> list[dict]:
    """Every variant's effect, best first."""
    effects = [variant_effect(cases, v) for v in (variants or variants_in(cases))]
    return sorted(effects, key=rank_key)


def select_top(effects: list[dict], top: int) -> list[str]:
    """The best ``top`` variant ids per base (from ``rank``), skipping variants that gain
    nothing on the initialized tracks."""
    picked: dict[str, list[str]] = {}
    for eff in effects:
        if eff["initialized"]["gained"] - eff["initialized"]["lost"] <= 0:
            continue
        lst = picked.setdefault(eff["base"], [])
        if len(lst) < top:
            lst.append(eff["variant"])
    return [v for lst in picked.values() for v in lst]


def verdict(by_os: dict[str, dict]) -> str:
    """Promotion verdict from one effect per OS: ``promote`` (passes on all three OSes),
    ``provisional`` (passes on every OS run, but not all three were run), or ``no``."""
    if not by_os or not all(e["passes_rule"] for e in by_os.values()):
        return "no"
    return "promote" if all(o in by_os for o in ALL_OSES) else "provisional"
