"""Build the static report site from one results directory per OS (``pse-bench report``).

Each OS's run is its own benchmark (scored against its own ground truth), so each gets
its own complete site; nothing is pooled across OSes. A switch in every
page's header moves between them, and the root page opens Linux, the neutral default:

    site/
      index.html          redirects to linux/ (or the first OS present)
      <os>/               one complete site per OS (linux, macos, windows):

      index.html          overview: solved counts, performance profiles, timing caveat
      about.html          how the benchmark runs: tracks, steps, verification, scoring
      solvers.html        every solver config: interface, scaling, presolve, options used
      steps.html          step robustness: solved rate vs step size
      presolve.html       paired effect of presolve and of WaterTAP scaling, per family
      cold.html           cold start: square problems solved from an uninitialized point
      retries.html        Pounce internal retries
      options.html        solver-option variants against their base config (sweeps, promoted variants)
      matrix.html         problem x case x solver states, with filters
      problems/<id>.html  per-problem detail tables with log links
      changes.html        changes since the previous run: versions, solved counts, cases
      trends.html         verified-solved rate per solver over runs, version markers
      os.html             OS differences: cases whose outcome differs between OS runs
      environment.html    versions, settings, executables
      logs/...            solver logs copied from the run
      assets/             style.css, app.js
      data/results.json   the results file the site was built from

Every chart has a table with the same numbers (the hover layer never gates a value).
"""

from __future__ import annotations

import html
import json
import re
import shutil
from importlib import resources
from pathlib import Path

from . import svg
from pse_nlp_benchmarker.environment import OS_LABELS

from .data import (
    COLD,
    GROUND_TRUTH,
    INIT_TRACKS,
    STEP_ORDER,
    TRACK_ORDER,
    VARIANT_LABELS,
    VARIANTS,
    Report,
    _median,
    cell_state,
    counted,
    family_and_variant,
    family_label,
    family_slots,
    load_results,
    os_differences,
    package_label,
    solver_sort_key,
    package_of,
)

REPO_URL = "https://github.com/avdudchenko/pse_nlp_benchmarker"
_HOOK_REF = re.compile(r"pse_nlp_benchmarker\.problems\.hooks\.([A-Za-z0-9_.]+)")


def source_links(pid: str) -> list[tuple[str, str]]:
    """GitHub links to a problem's JSON config and the benchmark hook modules it calls."""
    from pse_nlp_benchmarker.problems.config import _path_for_id, config_root

    try:
        path = _path_for_id(pid)
        text = path.read_text(encoding="utf-8")
    except Exception:
        return []
    blob = f"{REPO_URL}/blob/main/src/pse_nlp_benchmarker/problems/"  # same layout installed or not
    links = [("Config", f"{blob}configs/{pid.replace('.', '/', 1)}.json")]
    hooks = config_root().parent / "hooks"
    for mod in dict.fromkeys(_HOOK_REF.findall(text)):
        parts = mod.split(".")
        if hooks.joinpath(*parts).with_suffix(".py").exists():
            links.append((f"Hooks ({parts[-1]}.py)", f"{blob}hooks/{'/'.join(parts)}.py"))
    return links

NAV = [
    ("index.html", "Overview"),
    ("about.html", "How it works"),
    ("solvers.html", "Solvers"),
    ("steps.html", "Step robustness"),
    ("presolve.html", "Presolve & scaling"),
    ("hard.html", "Hard cases"),
    ("cold.html", "Cold start"),
    ("retries.html", "Pounce retries"),
    ("options.html", "Options"),
    ("matrix.html", "Results matrix"),
    ("changes.html", "Changes"),
    ("trends.html", "Trends"),
    ("os.html", "OS differences"),
    ("environment.html", "Environment"),
]
STATE_LABELS = {
    "verified": "verified solved",
    "unverified": "claimed success, failed verification",
    "failed": "failed",
    "setup": "build / state / config failed",
    "unscored": "unscored (ground truth failed)",
    "unavailable": "solver not installed",
}
SHORT_LABELS = {"setup": "setup", "unscored": "unscored", "unavailable": "n/a"}
SCORED_NOTE = "Scored solves only: cases where the ground truth reached a verified solution."
SCORED_NOTE_COLD = ("Scored solves only: problems whose square/base case the ground truth solved from the initialized "
                    "point, so the cold-start target is known to be feasible.")
TIMING_CAVEAT = (
    "<strong>Wall-clock times can be inaccurate.</strong> Runs on shared CI runners vary by tens of percent "
    "between runs. Read reliability (verified-solved rates) and iteration counts first; read time only where "
    "differences are large. Time profiles count ratios under 1.5× as ties."
)


def e(s) -> str:
    return html.escape("" if s is None else str(s), quote=True)


def pct(v):
    return "–" if v is None else f"{v * 100:.0f}%"


def num(v, fmt="{:g}"):
    if v is None:
        return "–"
    if isinstance(v, float):
        return fmt.format(v) if fmt != "{:g}" else f"{v:.3g}"
    return str(v)


def solver_label(s: str) -> str:
    fam, var = family_and_variant(s)
    base = family_label(fam)
    return base if var == "main" else f"{base} · {var}"


def os_label(o: str | None) -> str:
    return OS_LABELS.get(o or "", o or "unknown OS")


class SiteBuilder:
    def __init__(self, report: Report, out_dir: Path, results_dir: Path | None, history: list | None = None,
                 os_runs: dict | None = None, sweep_runs: dict | None = None):
        """``history``: earlier runs of this OS ``[(month, results)]``, oldest first
        (``versions.load_history``). ``os_runs``: ``{os: Report}`` for every OS in the
        site, this one included (the header switch and the OS differences page).
        ``sweep_runs``: stored sweep runs ``{sweep: {stage: {os: Report}}}``
        (``data.load_sweep_runs``), for the Options page.

        ``self.full`` has every case; ``self.r`` the initialized tracks only (square,
        optimize), which every aggregate view uses; ``self.cold`` the cold-start track.
        """
        self.full = report
        self.r = report.subset(INIT_TRACKS)
        self.cold = report.subset((COLD,))
        self.os = report.os
        self.os_runs = dict(os_runs or {self.os: report})
        self.os_list = list(self.os_runs)
        self.history = list(history or [])
        self.sweep_runs = dict(sweep_runs or {})
        self.out = Path(out_dir)
        self.results_dir = Path(results_dir) if results_dir else None
        self.slots_fam = family_slots(report.solvers)
        self.slots = {s: self.slots_fam[family_and_variant(s)[0]] for s in report.solvers}
        self.labels = {s: solver_label(s) for s in report.solvers}

    # ---------------------------------------------------------------- frame
    def page(self, filename: str, title: str, body: str, depth: int = 0) -> None:
        up = "../" * depth
        nav = "".join(
            f'<a href="{up}{href}"{" aria-current=page" if href == filename else ""}>{e(label)}</a>' for href, label in NAV
        )
        run = self.r.results
        # OS selector, at the top of every page: each OS is its own site, so it opens the same page there
        if len(self.os_list) > 1:
            def target(o):  # a problem page only exists where that OS's run has the problem
                if filename.startswith("problems/") and filename[len("problems/"):-len(".html")] not in self.os_runs[o].problems:
                    return "index.html"
                return filename

            opts = "".join(
                f'<option value="{up}../{e(o)}/{e(target(o))}"{" selected" if o == self.os else ""}>{e(os_label(o))}</option>'
                for o in self.os_list)
            os_switch = ('<div class="filters os-switch"><label>Operating system <select data-os-select>'
                         f'{opts}</select></label><span class="sub">Each OS is a separate run, scored on its own; '
                         'results are never combined across OSes.</span></div>')
        else:
            os_switch = (f'<div class="filters os-switch"><span class="sub">Operating system: '
                         f'<strong>{e(os_label(self.os))}</strong> (the only OS in this site)</span></div>')
        doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · PSE NLP Benchmark</title>
<link rel="stylesheet" href="{up}assets/style.css"></head>
<body>
<header class="site"><h1>PSE NLP Benchmark</h1><nav>{nav}</nav>
<span class="sub">{e(os_label(self.os))} run {e(run.get("run_id"))} · {e(run.get("started_at"))}</span>
<a class="repo" href="{REPO_URL}">GitHub</a></header>
<main>
{os_switch}
<h2>{e(title)}</h2>
{body}
</main>
<script src="{up}assets/app.js"></script>
</body></html>
"""
        path = self.out / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc, encoding="utf-8")

    def variant_select(self) -> str:
        opts = "".join(f'<option value="{v}">{e(VARIANT_LABELS[v])}</option>' for v in VARIANTS
                       if self.r.variant_solvers(v) != [GROUND_TRUTH] or v == "main")
        return (f'<div class="filters"><label>Solver variant <select data-variant-select>{opts}</select></label>'
                f'<span class="sub">ipopt-watertap (ground truth) appears in every variant.</span></div>')

    # ---------------------------------------------------------------- pages
    def build(self) -> Path:
        self.out.mkdir(parents=True, exist_ok=True)
        assets = self.out / "assets"
        assets.mkdir(exist_ok=True)
        for name in ("style.css", "app.js"):
            src = resources.files("pse_nlp_benchmarker") / "report" / "assets" / name
            (assets / name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        (self.out / "data").mkdir(exist_ok=True)
        (self.out / "data" / "results.json").write_text(json.dumps(self.r.results, indent=1, default=str), encoding="utf-8")
        self.log_links = self.copy_logs()
        self.overview()
        self.about()
        self.solvers_page()
        self.steps()
        self.presolve()
        self.hard()
        self.cold_page()
        self.retries()
        self.options_page()
        self.matrix()
        self.problem_pages()
        self.changes()
        self.trends()
        self.os_page()
        self.environment()
        return self.out / "index.html"

    def copy_logs(self) -> dict:
        links = {}
        if self.results_dir is None:
            return links
        for c in self.full.cases:
            for key in ("log_path", "worker_output_path"):
                rel = c.get(key)
                if not rel:
                    continue
                src = self.results_dir / rel
                if src.is_file():
                    dst = self.out / "logs" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
                    links[(c["case_id"], key)] = f"logs/{rel}"
        return links

    def overview(self):
        r = self.r
        keys = r.case_keys()
        scored = [c for c in r.cases if counted(c)]
        tiles = [
            ("Problems", len(r.problems)),
            ("Cases (problem × track × step)", len(keys)),
            ("Solver configs", len(r.solvers)),
            ("Verified solved (scored solves)", f"{sum(c['verified_solved'] for c in scored)} / {len(scored)}"),
            ("Hard cases (ground truth fails directly)", len(r.hard_keys())),
            ("Unscored cases", len(r.unscored_keys())),
        ]
        body = ['<div class="tiles">' + "".join(
            f'<div class="tile"><div class="label">{e(k)}</div><div class="value">{e(v)}</div></div>' for k, v in tiles) + "</div>"]
        body.append(f'<div class="caveat">{TIMING_CAVEAT}</div>')
        body.append(self.coverage())

        summary = r.solved_summary()
        order = sorted(summary, key=lambda x: solver_sort_key(x["solver"]))
        packages = self.packages_sorted()

        body.append(self.scoped_charts(order, packages))
        self.page("index.html", "Overview", "\n".join(body))

    def scoped_charts(self, order, packages) -> str:
        """The solved-rate chart and the performance profiles, in one block per (start, problems)
        scope, switched by two selectors: Problems (all, or one package) and Start
        (initialized tracks, or cold start). Cold starts are never mixed with the rest."""
        starts = [("initialized", self.r)] + ([(COLD, self.cold)] if self.cold.cases else [])
        scopes = ["all"] + (packages if len(packages) > 1 else [])
        sels = []
        if len(scopes) > 1:
            opts = "".join(f'<option value="{e(s)}">{e("All problems" if s == "all" else package_label(s))}</option>'
                           for s in scopes)
            sels.append(f'<label>Problems <select data-scope-select="package">{opts}</select></label>')
        if len(starts) > 1:
            sels.append('<label>Start <select data-scope-select="start">'
                        '<option value="initialized">Initialized (square + optimize)</option>'
                        '<option value="cold">Cold start (square, no initialization)</option></select></label>')
        out = []
        if sels:
            out.append('<div class="filters scope-bar">' + "".join(sels) +
                       '<span class="sub">These switch the solved-rate chart and the performance profiles below.</span></div>')
        for start, rr in starts:
            for scope in scopes:
                pkg = None if scope == "all" else scope
                out.append(f'<div data-scope-block data-package="{e(scope)}" data-start="{start}">'
                           + self.overview_charts(order, pkg, f"{start}-{scope}", rr) + "</div>")
        out.append(self.idaes_note(self.r))
        return "\n".join(out)

    def packages_sorted(self) -> list[str]:
        return sorted(self.r.packages, key=lambda p: package_label(p).lower())

    def overview_charts(self, order, package: str | None, scope: str, r: Report | None = None) -> str:
        """Solved-rate bars and the performance profiles, over all problems or one package."""
        r = r or self.r
        where = "all problems" if package is None else f"{package_label(package)} problems"
        if r.tracks == (COLD,):
            where += ", cold start"
        elif self.cold.cases:
            where += ", initialized start"
        summ = {x["solver"]: x for x in r.solved_summary(package)}
        ordered = [summ[x["solver"]] for x in order if x["solver"] in summ]
        if not any(x["n"] for x in ordered):
            return f'<div class="card"><p class="sub">No scored solves for {e(where)}.</p></div>'
        rows = [{"label": self.labels[x["solver"]], "value": x["rate"], "slot": self.slots.get(x["solver"], 0),
                 "text": f"{x['verified']}/{x['n']} ({pct(x['rate'])})",
                 "tip": f"{self.labels[x['solver']]}: {x['verified']} of {x['n']} scored solves verified ({where})"}
                for x in ordered if x["n"]]
        fams = []
        for x in ordered:
            item = (family_label(x["family"]), self.slots_fam[x["family"]], "rect")
            if x["n"] and item not in fams:
                fams.append(item)
        out = [f'<div class="card"><h3>Verified-solved rate per solver config: {e(where)}</h3>'
               f'<p class="sub">{SCORED_NOTE_COLD if r.tracks == (COLD,) else SCORED_NOTE}</p>'
               + svg.bar_rows(f"solved-bars-{scope}", rows, fams) + self.solved_table(ordered) + "</div>"]

        # performance profiles: one row per variant (main, presolve, WaterTAP scaling): iterations | wall time
        out.append(f"<h2>Performance profiles: {e(where)}</h2><p class=sub>Dolan–Moré profiles: the share of cases "
                   "each solver solves (verified) within τ times the best solver's iterations or time on that case. "
                   "Higher and further left is better; the right end is the solver's overall solved fraction. Solvers "
                   "with identical results draw on top of each other; the tables list every solver.</p>")
        for v in VARIANTS:
            solvers = r.variant_solvers(v)
            if v != "main" and solvers == [GROUND_TRUTH]:
                continue
            it = r.profile(solvers, "iterations", package=package)
            tm = r.profile(solvers, "time", tie=1.5, package=package)
            if not it["n_cases"]:
                continue
            cid = f"{v}-{scope}"
            out.append(f'<h3 class="row-title">{e(VARIANT_LABELS[v])}</h3><div class="grid-2">'
                       f'<div class="card"><h3>Iterations</h3>{svg.profile_chart(f"prof-it-{cid}", it, self.labels, self.slots, "τ (iterations ÷ best)")}'
                       f'{self.profile_table(it)}</div>'
                       f'<div class="card"><h3>Wall time</h3>{svg.profile_chart(f"prof-tm-{cid}", tm, self.labels, self.slots, "τ (time ÷ best, ties < 1.5×)")}'
                       f'{self.profile_table(tm)}</div></div>')
        return "".join(out)

    def coverage(self) -> str:
        """Problems in this run (with size) and the flowsheets excluded on purpose."""
        r = self.full
        bk = r.by_key()
        rows = []
        for pid in r.problems:
            keys = [k for k in r.case_keys() if k[0] == pid]
            size = next((c.get("size") for k in keys for c in bk[k].values() if c.get("size")), None) or {}
            tracks = sorted({k[1] for k in keys}, key=lambda t: TRACK_ORDER.index(t) if t in TRACK_ORDER else 9)
            rows.append(f'<tr><td>{e(pid.split(".", 1)[0])}</td><td><a href="problems/{e(pid)}.html">{e(pid)}</a></td>'
                        f'<td><code>{e(r.ground_truth(pid))}</code></td><td>{e(", ".join(tracks))}</td>'
                        f'<td class=num>{len(keys)}</td><td class=num>{e(size.get("n_vars", "–"))}</td>'
                        f'<td class=num>{e(size.get("n_cons", "–"))}</td></tr>')
        excluded = r.results.get("settings", {}).get("excluded") or []
        ex = "".join(f"<tr><td><code>{e(x.get('problem'))}</code></td><td>{e(x.get('reason'))}</td></tr>" for x in excluded)
        ex_html = (f"<h3>Excluded flowsheets ({len(excluded)})</h3><p class=sub>Not benchmarked on purpose, with the "
                   "reason (from <code>benchmarks.yaml</code>).</p><div class=table-wrap><table><thead><tr><th>Flowsheet</th>"
                   f"<th>Reason</th></tr></thead><tbody>{ex}</tbody></table></div>") if excluded else ""
        return ('<div class="card"><h3>Problems in this run</h3><div class=table-wrap><table><thead><tr><th>Package</th><th>Problem</th><th>Ground truth</th>'
                '<th>Tracks</th><th class=num>Cases</th><th class=num>Variables</th><th class=num>Constraints</th>'
                f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>{ex_html}</div>')

    def idaes_note(self, r: Report) -> str:
        """Why ipopt-idaes can stop earlier than the other configs (it runs IDAES's looser defaults)."""
        note = ""
        if "ipopt-idaes" in r.solvers:
            rtol = (r.results.get("settings") or {}).get("residual_tol") or 1e-6
            note = ('<p class="key-note"><strong>Tolerances differ for ipopt-idaes.</strong> It runs IDAES '
                    "<code>get_solver()</code> as shipped: Ipopt stops at <code>tol=1e-6</code> and "
                    "<code>constr_viol_tol=1e-4</code> (Ipopt's default) within 200 iterations. Every other config uses "
                    "<code>tol</code> and <code>constr_viol_tol</code> of 1e-8 and 3000 iterations. Every solution, "
                    f"whatever the solver's own tolerance, must pass the same independent residual check ({rtol:g}) to "
                    "count as verified, but ipopt-idaes can stop earlier on points the stricter configs keep "
                    'iterating on. See <a href="solvers.html#fam-ipopt-idaes">Solvers</a>.</p>')
        return note

    def solved_table(self, order) -> str:
        rows = []
        for x in order:
            fails = ", ".join(f"{k} {v}" for k, v in x["failures"].items()) or "–"
            rows.append(f"<tr><td>{e(self.labels[x['solver']])}</td><td><code>{e(x['solver'])}</code></td>"
                        f"<td class=num>{x['verified']}</td><td class=num>{x['n']}</td><td class=num>{pct(x['rate'])}</td>"
                        f"<td class=num>{x['claimed_but_unverified']}</td><td class=num>{num(x['median_iterations'])}</td>"
                        f"<td>{e(fails)}</td></tr>")
        return ("<details><summary>Table</summary><div class=table-wrap><table><thead><tr><th>Solver</th><th>Config</th>"
                "<th class=num>Verified</th><th class=num>Scored</th><th class=num>Rate</th>"
                "<th class=num>Claimed, failed check</th><th class=num>Median iterations (verified)</th>"
                "<th>Not verified, by status</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></details>")

    def profile_table(self, prof) -> str:
        rows = "".join(
            f"<tr><td><span class='key-line s{self.slots.get(s, 0)}'></span> {e(self.labels.get(s, s))}</td>"
            f"<td class=num>{pct(d['rho_at_1'])}</td><td class=num>{d['solved']}/{d['n']}</td></tr>"
            for s, d in prof["series"].items())
        return ("<details><summary>Table</summary><table><thead><tr><th>Solver</th><th class=num>Best (τ = 1)</th>"
                "<th class=num>Solved</th></tr></thead><tbody>" + rows + "</tbody></table></details>")

    def steps(self):
        r = self.r
        body = ['<p class="sub">Verified-solved rate at each step size, from easy (base) to hard (large). '
                'Every step starts from the same solved base point. Solvers with identical rates draw on top of '
                'each other; the table under each chart lists every solver.</p>', self.variant_select()]
        for v in VARIANTS:
            if v != "main" and r.variant_solvers(v) == [GROUND_TRUTH]:
                continue
            cards = []
            for track in ("square", "optimize"):
                series = r.step_robustness(v, track)
                if not any(x is not None for vals in series.values() for x in vals):
                    continue
                chart = svg.category_lines(f"steps-{v}-{track}", list(STEP_ORDER), series, self.labels, self.slots,
                                           "step size", "verified solved")
                rows = "".join(f"<tr><td>{e(self.labels[s])}</td>" + "".join(f"<td class=num>{pct(x)}</td>" for x in vals) + "</tr>"
                               for s, vals in series.items())
                table = ("<details><summary>Table</summary><table><thead><tr><th>Solver</th>" +
                         "".join(f"<th class=num>{s}</th>" for s in STEP_ORDER) + "</tr></thead><tbody>" + rows + "</tbody></table></details>")
                cards.append(f'<div class="card"><h3>{track.capitalize()} track</h3>{chart}{table}</div>')
            body.append(f'<div data-variant="{v}"><div class="grid-2">{"".join(cards)}</div></div>')
        self.page("steps.html", "Step robustness", "\n".join(body))

    def presolve(self):
        r = self.r
        rows = []
        for fam in dict.fromkeys(family_and_variant(s)[0] for s in r.solvers):
            for variant in ("presolve", "wtscale"):
                p = r.pair_effect(fam, variant)
                if p is None:
                    continue
                rows.append(
                    f"<tr><td><span class='key-rect s{self.slots_fam.get(fam, 0)}'></span> {e(family_label(fam))}</td>"
                    f"<td>{e(VARIANT_LABELS[variant])}</td><td class=num>{p['both']}</td><td class=num>{p['only_main']}</td>"
                    f"<td class=num>{p['only_variant']}</td><td class=num>{p['neither']}</td>"
                    f"<td class=num>{num(p['median_iteration_ratio'], '{:.2f}')}</td>"
                    f"<td class=num>{p['fewer_iterations']} / {p['same_iterations']} / {p['more_iterations']}</td></tr>")
        body = ('<p class="sub">Each variant against the same solver\'s main config on the same cases. '
                '"Only main" means the main config solved a case the variant did not, and the reverse for '
                '"only variant". The iteration ratio is variant ÷ main, over cases both solved; below 1 means the '
                'variant needed fewer iterations. WaterTAP-scaling rows use the same scaling as ipopt-watertap, so '
                'they should track it closely.</p>'
                '<div class="card table-wrap"><table><thead><tr><th>Solver</th><th>Variant</th><th class=num>Both solved</th>'
                '<th class=num>Only main</th><th class=num>Only variant</th><th class=num>Neither</th>'
                '<th class=num>Median iteration ratio</th><th class=num>Fewer / same / more iterations</th></tr></thead><tbody>'
                + ("".join(rows) or "<tr><td colspan=8>No paired variants in this run.</td></tr>") + "</tbody></table></div>")
        self.page("presolve.html", "Presolve & scaling effects", body)

    def hard(self):
        r = self.r
        keys = r.hard_keys()
        bk = r.by_key()
        summ = r.hard_summary()
        rows = [{"label": self.labels[x["solver"]], "value": x["rate"], "slot": self.slots.get(x["solver"], 0),
                 "text": f"{x['solved']}/{x['n']}",
                 "tip": f"{self.labels[x['solver']]}: solved {x['solved']} of {x['n']} hard cases "
                        f"({x['agrees']} agree with the reference)"} for x in summ]
        solvers = [x["solver"] for x in summ]
        head = "<tr><th>Case</th><th>Feasibility evidence</th><th>Ground truth</th>" + "".join(
            f'<th class=num><span class="key-rect s{self.slots.get(s, 0)}"></span> <code>{e(s)}</code></th>' for s in solvers) + "</tr>"
        body_rows = []
        for k in keys:
            row = bk[k]
            gt = row.get(r.ground_truth(k[0]), {})
            feas = (gt.get("feasibility") or next(iter(row.values())).get("feasibility") or {})
            cont = feas.get("continuation") or {}
            ev = feas.get("evidence") or "–"
            if ev == "continuation":
                ev = f"continuation ({cont.get('solves')} solves)"
            cells = "".join(f'<td class="cell num">{self.state_html(row[s]) if s in row else ""}</td>' for s in solvers)
            body_rows.append(f"<tr><td>{self.case_link(next(iter(row.values())))}</td><td>{e(ev)}</td>"
                             f"<td>{self.state_html(gt) if gt else '–'}</td>{cells}</tr>")
        intro = ('<p class="sub">Step cases that the problem&#39;s ground truth (ipopt-watertap, or the solver the '
                 'flowsheet&#39;s own package uses) fails to solve directly, but whose target is feasible in practice: '
                 'the ground truth reaches it by continuation (walking from the solved base point in small substeps), '
                 'or another solver reaches a verified solution. Solutions are compared with the continuation solution when there is one.</p>')
        if not keys:
            body = intro + '<div class="card">No hard cases in this run: the ground truth solved every step directly.</div>'
        else:
            body = (intro + '<div class="card"><h3>Hard cases solved, per solver config</h3>' + svg.bar_rows("hard-bars", rows) +
                    '</div>' + self.state_key() +
                    '<p class="sub">Each cell is the solver&#39;s direct solve of that case: its color is the result and '
                    'the number is the iteration count. Hover a cell for status and wall time; the Ground truth column '
                    'is the direct solve of the problem&#39;s ground truth.</p>'
                    '<div class="card table-wrap"><table class="matrix"><thead>' + head +
                    "</thead><tbody>" + "".join(body_rows) + "</tbody></table></div>")
        self.page("hard.html", "Hard cases", body)

    def retries(self):
        r = self.r
        summ = r.retry_summary()
        rows = "".join(
            f"<tr><td>{e(self.labels[x['solver']])}</td><td class=num>{x['verified']}/{x['n']}</td>"
            f"<td class=num>{x['first_attempt_verified']}/{x['n']}</td><td class=num>{x['with_retries']}</td>"
            f"<td class=num>{x['promoted']}</td><td class=num>{x['extra_iterations']}</td>"
            f"<td>{e(', '.join(f'{k} ({v})' for k, v in x['strategies'].items()) or '–')}</td></tr>" for x in summ)
        cases = "".join(
            f"<tr><td>{self.case_link(x['case'])}</td><td>{e(self.labels.get(x['case']['solver'], x['case']['solver']))}</td>"
            f"<td>{self.state_html(x['case'])}</td><td class=num>{x['count']}</td><td>{e(', '.join(x['strategies']))}</td>"
            f"<td>{'yes' if x['promoted'] else 'no'}</td><td class=num>{e(' + '.join(map(str, x['per_attempt'])))}</td></tr>"
            for x in r.retries())
        body = ('<p class="sub">Pounce runs with its internal retries on, as shipped. "Solved on first attempt" (no '
                'retry) is the number to compare with Ipopt\'s single attempt. The headline iteration counts '
                'elsewhere are totals over all attempts.</p>'
                '<div class="card table-wrap"><table><thead><tr><th>Config</th><th class=num>Verified (with retries)</th>'
                '<th class=num>Verified on first attempt</th><th class=num>Cases with retries</th>'
                '<th class=num>Retries promoted</th><th class=num>Extra iterations spent</th><th>Strategies fired</th>'
                '</tr></thead><tbody>' + (rows or "<tr><td colspan=7>No Pounce configs in this run.</td></tr>") +
                '</tbody></table></div><h3>Cases with retries</h3><div class="card table-wrap"><table><thead><tr><th>Case</th>'
                '<th>Config</th><th>Result</th><th class=num>Retries</th><th>Strategies</th><th>Promoted</th>'
                '<th class=num>Iterations per attempt</th></tr></thead><tbody>' +
                (cases or "<tr><td colspan=7>No retries fired.</td></tr>") + "</tbody></table></div>")
        self.page("retries.html", "Pounce internal retries", body)

    # ---------------------------------------------------------------- options
    def _effect_rows(self, effects: list[dict], options_of, verdicts: dict | None = None) -> str:
        rows = []
        for eff in effects:
            i, c = eff["initialized"], eff["cold"]
            v = eff["variant"]
            tag = v.partition("+")[2]
            ratio = num(i["geomean_iteration_ratio"], "{:.2f}")
            moved = f"{i['push_moved_base']} → {i['push_moved_variant']}"
            rule = "passes" if eff["passes_rule"] else "–"
            cells = (f"<td><code>{e(tag)}</code></td><td class=sub>{e(options_of(v))}</td>"
                     f"<td class=num>{i['gained']}</td><td class=num>{i['lost']}</td><td class=num>{i['both']}</td>"
                     f"<td class=num>{ratio}</td><td class=num>+{c['gained']} / −{c['lost']}</td>"
                     f"<td class=num>{i['new_disagreements'] + c['new_disagreements']}</td><td class=num>{moved}</td>"
                     f"<td>{rule}</td>")
            if verdicts is not None:
                cells += f"<td>{e(verdicts.get(v, '–'))}</td>"
            rows.append(f"<tr>{cells}</tr>")
        head = ("<tr><th>Variant</th><th>Options changed</th><th class=num>Gained</th><th class=num>Lost</th>"
                "<th class=num>Both solved</th><th class=num>Iteration ratio</th><th class=num>Cold start +/−</th>"
                "<th class=num>New disagreements</th><th class=num>Moved starts (base → variant)</th>"
                "<th>Rule (this OS)</th>" + ("<th>Verdict (all OSes)</th>" if verdicts is not None else "") + "</tr>")
        return f'<div class="table-wrap"><table><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table></div>'

    def _case_lists(self, effects: list[dict]) -> str:
        items = []
        for eff in effects:
            i, c = eff["initialized"], eff["cold"]
            parts = [(label, cases) for label, cases in (("gained", i["gained_cases"]), ("lost", i["lost_cases"]),
                                                          ("gained, cold", c["gained_cases"]), ("lost, cold", c["lost_cases"]))
                     if cases]
            if parts:
                items.append(f"<li><code>{e(eff['variant'])}</code>: " + "; ".join(
                    f"{label}: {e(', '.join(cases))}" for label, cases in parts) + "</li>")
        return ("<details><summary>Cases gained and lost</summary><ul>" + "".join(items) + "</ul></details>") if items else ""

    def _variant_bars(self, chart_id: str, report: Report, base: str, effects: list[dict]) -> str:
        init = report.subset(INIT_TRACKS)
        by_solver = {row["solver"]: row for row in init.solved_summary()}
        order = [base] + [eff["variant"] for eff in effects if eff["base"] == base]
        rows = []
        for s in order:
            x = by_solver.get(s)
            if not x or not x["n"]:
                continue
            name = "base" if s == base else s.partition("+")[2]
            rows.append({"label": name, "value": x["rate"], "slot": self.slots_fam.get(family_and_variant(base)[0], 1)
                         if s == base else 0, "text": f"{x['verified']}/{x['n']}",
                         "tip": f"{s}: {x['verified']} of {x['n']} scored square and optimize cases verified solved"})
        return svg.bar_rows(chart_id, rows) if rows else ""

    def options_page(self):
        from pse_nlp_benchmarker.sweeps import SweepError, load_sweeps, variant_overrides
        from pse_nlp_benchmarker.sweeps.analysis import rank, variants_in, verdict

        def options_of(v):
            try:
                return ", ".join(f"{k}={x}" for k, x in (variant_overrides(v) or {}).items())
            except SweepError:
                return "(variant no longer defined)"

        b = ['<p class="sub">An option variant is a solver config with some options changed, named '
             '<code>base+tag</code> (for example <code>ipopt_v2_presolve+bp_1e-8</code>). Each variant is compared '
             'with its base config case by case: <strong>gained</strong> is a case the variant solved and the base '
             'did not, <strong>lost</strong> the reverse, both on the square and optimize tracks; cold starts are '
             'counted apart, as the regression check. The iteration ratio is the geometric mean of variant ÷ base '
             'over cases both solved (below 1: fewer iterations). <strong>Moved starts</strong> counts cases whose '
             'start the bound push moved: the solver\'s first iterate is more than 100 times as infeasible as the '
             'restored starting point.</p>'
             '<div class="card"><h3>How variants are tested</h3><ol>'
             '<li><strong>Screen.</strong> Every variant in a sweep runs on a screening set of problems, on Linux.</li>'
             '<li><strong>Confirm.</strong> The best few per base run on every problem and every OS.</li>'
             '<li><strong>Promote.</strong> A variant that passes the rule on every OS joins the monthly run '
             'through a reviewed pull request, and from then on appears on every page.</li></ol>'
             '<p><strong>Promotion rule</strong>, per OS: on the square and optimize tracks the variant gains at least '
             'one case and loses none; no new disagreements with the reference solution on any track; and no net '
             'loss on cold starts.</p></div>']

        promoted = variants_in(self.full.cases)
        if promoted:
            effects = rank(self.full.cases, promoted)
            b.append('<h3>In the monthly run</h3><p class="sub">Variants in this run\'s solver list, against their base '
                     'config in the same run.</p><div class="card">' + self._effect_rows(effects, options_of) +
                     self._case_lists(effects) + '</div>')
        else:
            b.append('<p class="sub">No option variant is in the monthly run yet.</p>')

        sweeps = load_sweeps()
        order = sorted(sweeps, key=lambda s: (s != "bound_push", s))
        b.append("<h3>Sweeps</h3>")
        for sid in order:
            sweep = sweeps[sid]
            stages = self.sweep_runs.get(sid, {})
            report, stage, note = None, None, ""
            for st in ("confirm", "screen"):
                if self.os in stages.get(st, {}):
                    report, stage = stages[st][self.os], st
                    break
            if report is None and "linux" in stages.get("screen", {}):
                report, stage = stages["screen"]["linux"], "screen"
                note = " The screen stage runs on Linux only, so this is the Linux run."
            card = [f'<div class="card" id="sweep-{e(sid)}"><h3>{e(sweep.title)} <span class=sub>({e(sid)})</span></h3>'
                    f'<p>{e(sweep.description)}</p>']
            if report is None:
                vrows = "".join(f"<tr><td><code>{e(v.tag)}</code></td><td class=sub>"
                                f"{e(', '.join(f'{k}={x}' for k, x in v.options.items()))}</td>"
                                f"<td>{e(', '.join(v.only) if v.only else 'all bases')}</td></tr>"
                                for v in sweep.variants.values())
                card.append('<p class="sub">Not run yet. Variants:</p><div class="table-wrap"><table><thead><tr>'
                            '<th>Variant</th><th>Options</th><th>Bases</th></tr></thead><tbody>' + vrows +
                            '</tbody></table></div></div>')
                b.append("".join(card))
                continue
            res = report.results
            effects = rank(report.cases)
            verdicts = None
            if stage == "confirm":
                by_os = {o: {eff["variant"]: eff for eff in rank(r.cases)} for o, r in stages["confirm"].items()}
                verdicts = {eff["variant"]: verdict({o: d[eff["variant"]] for o, d in by_os.items()
                                                     if eff["variant"] in d}) for eff in effects}
            card.append(f'<p class="sub">Stage: <strong>{e(stage)}</strong> · {e(os_label(report.os))} run '
                        f'{e(res.get("run_id"))} · {len(report.problems)} problems · tracks '
                        f'{e(", ".join((res.get("settings") or {}).get("tracks", [])))}.{note}</p>')
            for base in sweep.base:
                mine = [eff for eff in effects if eff["base"] == base]
                if not mine:
                    continue
                card.append(f'<h4>{e(self.labels.get(base, solver_label(base)))} <span class=sub>(<code>{e(base)}</code>)'
                            '</span></h4><p class="sub">Verified-solved rate on the square and optimize tracks, base first, '
                            'then the variants from best to worst.</p>'
                            + self._variant_bars(f"sweep-{sid}-{base}", report, base, mine)
                            + self._effect_rows(mine, options_of, verdicts) + self._case_lists(mine))
            card.append("</div>")
            b.append("".join(card))
        self.page("options.html", "Solver options", "".join(b))

    def state_html(self, c, depth=0) -> str:
        st = cell_state(c)
        it = c.get("iterations")
        text = f"{it}" if it is not None and st in ("verified", "unverified", "failed") else ""
        tip = (f"{self.labels.get(c['solver'], c['solver'])}: {STATE_LABELS[st]} · status {c.get('status')}"
               f" · iterations {it if it is not None else '–'} · wall {num(c.get('wall_time_s'), '{:.2f}')} s")
        agr = c.get("agreement") or {}
        if agr and not agr.get("agrees"):
            tip += f" · differs from ground truth (max rel diff {num(agr.get('max_rel_diff'), '{:.1e}')})"
        link = self.log_links.get((c["case_id"], "log_path"))
        text = text or SHORT_LABELS.get(st, "")
        inner = f'<span class="state {st}" title="{e(tip)}">{e(text)}</span>'
        if link:
            inner = f'<a href="{"../" * depth}{e(link)}">{inner}</a>'
        return inner

    def case_link(self, c, depth=0) -> str:
        pid = c["problem"]
        return f'<a href="{"../" * depth}problems/{e(pid)}.html">{e(pid)}</a> · {e(c["track"])} · {e(c["step"])}'

    def state_key(self) -> str:
        return ('<div class="key">' + "".join(f'<span class="state {k}">{e(v)}</span>' for k, v in STATE_LABELS.items())
                + '<span class="key-note">Number in a cell = iterations (total over attempts for Pounce retries). '
                  'Hover for status and wall time.</span></div>')

    def matrix(self):
        r = self.full
        bk = r.by_key()
        solvers = sorted(r.solvers, key=solver_sort_key)
        packages = sorted({p.split(".", 1)[0] for p in r.problems})
        filt = ('<div class="filters">'
                f'<label>Package <select data-filter="package"><option value="">all</option>{"".join(f"<option>{e(p)}</option>" for p in packages)}</select></label>'
                f'<label>Problem <select data-filter="problem"><option value="">all</option>{"".join(f"<option>{e(p)}</option>" for p in r.problems)}</select></label>'
                f'<label>Track <select data-filter="track"><option value="">all</option>{"".join(f"<option>{t}</option>" for t in TRACK_ORDER if any(k[1] == t for k in r.case_keys()))}</select></label>'
                f'<label>Step <select data-filter="step"><option value="">all</option>{"".join(f"<option>{s}</option>" for s in STEP_ORDER)}</select></label>'
                '</div>')
        head = "<tr><th>Case</th>" + "".join(
            f'<th class=num title="{e(self.labels[s])}"><span class="key-rect s{self.slots.get(s, 0)}"></span> <code>{e(s)}</code></th>'
            for s in solvers) + "</tr>"
        rows = []
        for k in r.case_keys():
            p, t, st = k
            cells = "".join(f'<td class="cell num">{self.state_html(bk[k][s]) if s in bk[k] else ""}</td>' for s in solvers)
            rows.append(f'<tr data-row data-package="{e(p.split(".", 1)[0])}" data-problem="{e(p)}" data-track="{e(t)}" '
                        f'data-step="{e(st)}"><td><a href="problems/{e(p)}.html">{e(p)}</a> · {e(t)} · {e(st)}</td>{cells}</tr>')
        body = ('<p class="sub">Every case × solver config. The number is iterations (total over attempts); hover a '
                'cell for status and time, and click it for the solver log.</p>' + filt + self.state_key() +
                '<div class="card table-wrap"><table class="matrix"><thead>' + head + "</thead><tbody>" +
                "".join(rows) + "</tbody></table></div>")
        self.page("matrix.html", "Results matrix", body)

    def problem_pages(self):
        r = self.full
        bk = r.by_key()
        for pid in r.problems:
            keys = [k for k in r.case_keys() if k[0] == pid]
            sizes = [c.get("size") for k in keys for c in bk[k].values() if c.get("size")]
            size = sizes[0] if sizes else {}
            parts = [f'<p class="sub">{e(pid)} · {len(keys)} cases · model size {e(size.get("n_vars"))} variables, '
                     f'{e(size.get("n_cons"))} constraints, {e(size.get("nnz_jac"))} Jacobian nonzeros '
                     f'(square base problem)</p>']
            src = source_links(pid)
            if src:
                parts.append('<p class="sub source">' + " · ".join(
                    f'<a href="{e(url)}">{e(label)}</a>' for label, url in src) + "</p>")
            parts.append(self.state_key())
            for k in keys:
                _, t, st = k
                gt = bk[k].get(r.ground_truth(pid))
                step_info = ((gt or next(iter(bk[k].values()))).get("case_info") or {}).get("step") or {}
                target = f" · target {e(step_info.get('target'))} = {num(step_info.get('value'))}" if step_info.get("value") is not None else ""
                rows = []
                for s in sorted(bk[k], key=solver_sort_key):
                    c = bk[k][s]
                    agr = c.get("agreement") or {}
                    v = c.get("verification") or {}
                    links = " ".join(f'<a href="../{e(self.log_links[(c["case_id"], key)])}">{lbl}</a>'
                                     for key, lbl in (("log_path", "log"), ("worker_output_path", "worker"))
                                     if (c["case_id"], key) in self.log_links)
                    rows.append(
                        f"<tr><td>{e(self.labels.get(s, s))}</td><td>{self.state_html(c, depth=1)}</td><td>{e(c.get('status'))}</td>"
                        f"<td class=num>{num(c.get('iterations'))}</td><td class=num>{num((c.get('retries') or {}).get('count'))}</td>"
                        f"<td class=num>{num(c.get('wall_time_s'), '{:.2f}')}</td><td class=num>{num(c.get('objective'), '{:.6g}')}</td>"
                        f"<td class=num>{num(v.get('max_residual', v.get('max_rel_residual')), '{:.1e}')}</td>"
                        f"<td class=num>{num(agr.get('max_rel_diff'), '{:.1e}') if agr else '–'}</td><td>{links}</td></tr>")
                scored_note = "" if not gt or gt.get("scored") is not False else ' <span class="state unscored">unscored: ground truth did not solve</span>'
                parts.append(
                    f"<h3>{e(t)} · {e(st)}{target}{scored_note}</h3><div class='card table-wrap'><table><thead><tr><th>Solver</th>"
                    "<th>Result</th><th>Status</th><th class=num>Iterations</th><th class=num>Retries</th><th class=num>Wall s</th>"
                    "<th class=num>Objective</th><th class=num>Max residual</th><th class=num>Diff vs ground truth</th>"
                    "<th>Logs</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
            self.page(f"problems/{pid}.html", pid, "\n".join(parts), depth=1)

    def changes(self):
        """Changes since the previous run in the history."""
        from pse_nlp_benchmarker.versions import ITER_RTOL, result_diff

        if not self.history:
            body = ('<div class="card">No earlier run in the history, so there is nothing to compare with yet. '
                    'From the second run on, this page lists what changed since the previous one.</div>')
            self.page("changes.html", "Changes since last run", body)
            return
        prev_month, prev = self.history[-1]
        d = result_diff(prev, self.r.results)
        self.diff = d
        s = d["summary"]
        vrows = "".join(f"<tr><td>{e(v['label'])}</td><td><code>{e(v['old'])}</code></td><td><code>{e(v['new'])}</code></td></tr>"
                        for v in d["versions"]) or "<tr><td colspan=3>None of the tracked versions changed.</td></tr>"
        moved = [r for r in d["solver_counts"] if r["delta"]]
        crow = "".join(f"<tr><td>{e(self.labels.get(r['solver'], r['solver']))}</td><td>{e(r['track'])}</td>"
                       f"<td class=num>{r['old']}</td><td class=num>{r['new']}</td><td class=num>{r['delta']:+d}</td></tr>"
                       for r in moved) or "<tr><td colspan=5>No solver&#39;s verified-solved count changed.</td></tr>"
        kinds = {"solved": "newly solved", "lost": "no longer solved", "iterations": f"iterations changed &gt; {ITER_RTOL:.0%}"}
        rows = []
        order = {"lost": 0, "solved": 1, "iterations": 2}
        for c in sorted(d["changes"], key=lambda c: (order[c["kind"]], c["case_id"])):
            tag = ", ".join(c["versions"]) or "none (likely noise)"
            it = f"{c['old_iterations'] if c['old_iterations'] is not None else '–'} → {c['new_iterations'] if c['new_iterations'] is not None else '–'}"
            rows.append(f"<tr><td><code>{e(c['case_id'])}</code></td><td><span class='change {c['kind']}'>{kinds[c['kind']]}</span></td>"
                        f"<td>{e(c['old_status'])} → {e(c['new_status'])}</td><td class=num>{e(it)}</td><td>{e(tag)}</td></tr>")
        case_tbl = ("<div class='card table-wrap'><table><thead><tr><th>Case</th><th>Change</th><th>Status</th>"
                    "<th class=num>Iterations</th><th>Tagged version changes</th></tr></thead><tbody>"
                    + ("".join(rows) or "<tr><td colspan=5>No case changed.</td></tr>") + "</tbody></table></div>")
        tiles = [("Compared with", f"{prev_month} ({prev.get('run_id')})"), ("Newly solved", s["solved"]),
                 ("No longer solved", s["lost"]), (f"Iterations changed > {ITER_RTOL:.0%}", s["iterations"]),
                 ("Changes with no version change", s["untagged"]), ("Cases added / removed", f"{s['added']} / {s['removed']}")]
        body = ('<div class="tiles">' + "".join(f'<div class="tile"><div class="label">{e(k)}</div><div class="value">{e(v)}</div></div>'
                                                for k, v in tiles) + "</div>"
                '<p class="sub">A case changed when it flips verified-solved status, or changes its iteration count by more '
                f'than {ITER_RTOL:.0%} while verified in both runs. Each change is tagged with the version changes that can '
                'affect it (its solver&#39;s packages and executable, its problem&#39;s package, and the benchmarker code). '
                'A change with no tag happened without any tracked version change, so it is likely run-to-run noise: '
                'results near feasibility limits are not always reproducible.</p>'
                "<div class='grid-2'><div class='card'><h3>Version changes</h3><table><thead><tr><th>Dependency</th><th>Old</th>"
                f"<th>New</th></tr></thead><tbody>{vrows}</tbody></table></div>"
                "<div class='card'><h3>Solved-count changes</h3><table><thead><tr><th>Solver</th><th>Track</th>"
                f"<th class=num>Old</th><th class=num>New</th><th class=num>Change</th></tr></thead><tbody>{crow}</tbody></table></div></div>"
                "<h3>Changed cases</h3>" + case_tbl)
        if d["added"] or d["removed"]:
            body += ("<details><summary>Cases added or removed (new or dropped problems or solvers)</summary><p class=sub>"
                     + e(", ".join(d["added"][:200])) + "</p><p class=sub>" + e(", ".join(d["removed"][:200])) + "</p></details>")
        self.page("changes.html", "Changes since last run", body)

    def trends(self):
        """Verified-solved rate per solver over the runs in the history plus this one."""
        from pse_nlp_benchmarker.versions import run_month, trends

        runs = self.history + [(run_month(self.r.results) or "this run", self.r.results)]
        t = trends(runs)
        if len(runs) < 2:
            body = ('<div class="card">Only one run so far. Trends appear from the second run on: the '
                    'verified-solved rate of each solver config per run, with a marker where versions changed.</div>')
            self.page("trends.html", "Trends", body)
            return
        marks = [(m["index"], "versions changed") for m in t["markers"]]
        body = ['<p class="sub">Verified-solved rate per solver config over runs on this OS (scored cases on the initialized tracks only). Dashed '
                'rules mark runs where tracked versions changed; the table below lists them.</p>']
        for v in VARIANTS:
            solvers = [s for s in t["solvers"] if family_and_variant(s)[1] == v or s == GROUND_TRUTH]
            if not solvers or (v != "main" and solvers == [GROUND_TRUTH]):
                continue
            series = {s: t["rates"][s] for s in solvers}
            slots = {s: self.slots.get(s, family_slots([s]).get(family_and_variant(s)[0], 0)) for s in solvers}
            labels = {s: self.labels.get(s, solver_label(s)) for s in solvers}
            body.append(f'<div class="card"><h3>{e(VARIANT_LABELS[v])}</h3>'
                        + svg.category_lines(f"trend-{v}", t["months"], series, labels, slots, "run (month)",
                                             "verified-solved rate", annotations=marks) + "</div>")
        def changed(versions):
            return ", ".join(f"{x['label']}: {x['old']} → {x['new']}" for x in versions)

        vrows = "".join(f"<tr><td>{e(m['month'])}</td><td>{e(changed(m['versions']))}</td></tr>"
                        for m in t["markers"]) or "<tr><td colspan=2>No tracked version changed across these runs.</td></tr>"
        head = "".join(f"<th class=num>{e(m)}</th>" for m in t["months"])
        crow = "".join(
            f"<tr><td>{e(self.labels.get(s, solver_label(s)))}</td>"
            + "".join(f"<td class=num>{(str(x['verified']) + '/' + str(x['n'])) if x else '–'}</td>" for x in t["counts"][s])
            + "</tr>" for s in t["solvers"])
        body.append("<div class='card'><h3>Version changes</h3><table><thead><tr><th>Run</th><th>Changed</th></tr></thead>"
                    f"<tbody>{vrows}</tbody></table></div>"
                    f"<details><summary>Table: verified / scored per run</summary><div class=table-wrap><table><thead><tr><th>Solver</th>{head}"
                    f"</tr></thead><tbody>{crow}</tbody></table></div></details>")
        self.page("trends.html", "Trends", "".join(body))

    def cold_page(self):
        """Cold start: the square/base problem solved from an uninitialized point."""
        r = self.cold
        intro = ('<p class="sub">A cold start solves each problem&#39;s square/base case from an uninitialized point. '
                 'The problem is exactly square/base (the same fixed values, parameters and active constraints), but '
                 'every free variable starts where the flowsheet&#39;s build and setup steps leave it, before any '
                 'initialization routine runs. A user whose initialization fails starts from this point. '
                 'The ground truth already solved this problem from the initialized point, so a cold case is scored '
                 'whenever square/base is, and every verified cold solution '
                 'is compared with that initialized-start solution: a disagreement means the solver found a different '
                 'local solution. Cold results are never mixed into the initialized-start numbers.</p>')
        if not r.cases:
            self.page("cold.html", "Cold start", intro + '<div class="card">No cold-start cases in this run.</div>')
            return
        full = self.full.by_key()
        keys = r.case_keys()
        gt_ok = sum(bool(full[k].get(r.ground_truth(k[0]), {}).get("verified_solved")) for k in keys)
        n_scored = sum(1 for k in keys if any(c.get("scored") for c in full[k].values()))
        tiles = [("Problems with a cold start", len(keys)), ("Scored", n_scored),
                 ("Ground truth solves cold", f"{gt_ok} / {len(keys)}")]
        body = [intro, '<div class="tiles">' + "".join(
            f'<div class="tile"><div class="label">{e(k)}</div><div class="value">{e(v)}</div></div>' for k, v in tiles)
            + "</div>"]
        body.append('<p class="sub">Solved rates and performance profiles for cold starts are on the '
                    '<a href="index.html">Overview</a> (Start: cold start).</p>')
        body.append(self.cold_vs_initialized(keys))

        solvers = sorted(r.solvers, key=solver_sort_key)
        head = "<tr><th>Problem</th><th>Same problem from the initialized point (ground truth)</th>" + "".join(
            f'<th class=num title="{e(self.labels.get(s, s))}"><span class="key-rect s{self.slots.get(s, 0)}"></span> '
            f'<code>{e(s)}</code></th>' for s in solvers) + "</tr>"
        rows = []
        for k in keys:
            ref = full.get((k[0], "square", "base"), {}).get(r.ground_truth(k[0]))
            cells = "".join(f'<td class="cell num">{self.state_html(full[k][s]) if s in full[k] else ""}</td>' for s in solvers)
            rows.append(f'<tr><td><a href="problems/{e(k[0])}.html">{e(k[0])}</a></td>'
                        f'<td>{self.state_html(ref) if ref else "–"}</td>{cells}</tr>')
        body.append("<h2>Cold-start cases</h2>" + self.state_key() +
                    '<div class="card table-wrap"><table class="matrix"><thead>' + head + "</thead><tbody>"
                    + "".join(rows) + "</tbody></table></div>")
        self.page("cold.html", "Cold start", "\n".join(body))

    def cold_vs_initialized(self, keys) -> str:
        """Per solver: the cold case against the same solver's square/base case."""
        bk = self.full.by_key()
        rows = []
        for s in sorted(self.cold.solvers, key=solver_sort_key):
            both = only_init = only_cold = neither = differs = 0
            ratios = []
            for k in keys:
                c, i = bk[k].get(s), bk.get((k[0], "square", "base"), {}).get(s)
                if c is None or i is None or c.get("scored") is False or c.get("status") == "solver_unavailable":
                    continue
                vc, vi = bool(c.get("verified_solved")), bool(i.get("verified_solved"))
                both += vc and vi
                only_init += vi and not vc
                only_cold += vc and not vi
                neither += not (vc or vi)
                if vc and (c.get("agreement") or {}).get("agrees") is False:
                    differs += 1
                if vc and vi and c.get("iterations") is not None and i.get("iterations") is not None:
                    ratios.append(max(c["iterations"], 1) / max(i["iterations"], 1))
            if not (both or only_init or only_cold or neither):
                continue
            med = _median(ratios)
            rows.append(f"<tr><td><span class='key-rect s{self.slots.get(s, 0)}'></span> {e(self.labels.get(s, s))}</td>"
                        f"<td class=num>{both}</td><td class=num>{only_init}</td><td class=num>{only_cold}</td>"
                        f"<td class=num>{neither}</td><td class=num>{differs}</td>"
                        f"<td class=num>{num(med, '{:.2f}')}</td></tr>")
        return ('<div class="card"><h3>Cold start against the initialized start</h3><p class="sub">Each solver&#39;s cold '
                'case against its own square/base case (the same problem, from the initialized point), over scored '
                'cold cases. "Different solution" counts verified cold solutions whose key outputs differ from the '
                'initialized-start ground truth. The iteration ratio is cold ÷ initialized, over cases both solved.</p>'
                '<div class=table-wrap><table><thead><tr><th>Solver</th><th class=num>Both solved</th>'
                '<th class=num>Only initialized</th><th class=num>Only cold</th><th class=num>Neither</th>'
                '<th class=num>Different solution</th><th class=num>Median iteration ratio</th></tr></thead><tbody>'
                + ("".join(rows) or "<tr><td colspan=7>No scored cold cases.</td></tr>") + "</tbody></table></div></div>")

    def os_page(self):
        """Cases whose outcome differs between OS runs. Never pooled or ranked."""
        intro = ('<p class="sub">The benchmark runs separately on each operating system, and each run is scored against '
                 'its own ground truth on that OS. This page lists the cases whose outcome differs between OSes, '
                 'without ranking the OSes or combining their results, so problems specific to one OS stand out: for '
                 'example a flowsheet whose scaling is good enough on one OS but not on another, or a solver build that '
                 'behaves differently. Use the OS switch in the header to see each run in full.</p>')
        if len(self.os_runs) < 2:
            self.page("os.html", "OS differences", intro + f'<div class="card">Only one OS ({e(os_label(self.os))}) '
                      'is in this site, so there is nothing to compare.</div>')
            return
        d = os_differences(self.os_runs)
        oses = d["oses"]
        envs = {o: self.os_runs[o].results.get("environment") or {} for o in oses}
        body = [intro, self.os_environment_table(oses, envs)]

        head = "<tr><th>Solver</th><th class=num>Cases on 2+ OSes</th><th class=num>Same outcome everywhere</th>" + "".join(
            f"<th class=num>Solved only on {e(os_label(o))}</th><th class=num>Failed only on {e(os_label(o))}</th>"
            for o in oses) + "<th>Not available on</th></tr>"
        rows = []
        for s in sorted(set(d["per_solver"]) | set(d["unavailable"]), key=solver_sort_key):
            ps = d["per_solver"].get(s) or {"n": 0, "same": 0, "only_solved": {}, "only_failed": {}}
            rows.append(f"<tr><td><span class='key-rect s{self.slots.get(s, 0)}'></span> {e(self.labels.get(s, solver_label(s)))}</td>"
                        f"<td class=num>{ps['n']}</td><td class=num>{ps['same']}</td>" + "".join(
                            f"<td class=num>{ps['only_solved'].get(o, 0)}</td><td class=num>{ps['only_failed'].get(o, 0)}</td>"
                            for o in oses)
                        + f"<td>{e(', '.join(os_label(o) for o in d['unavailable'].get(s, [])) or '–')}</td></tr>")
        body.append('<div class="card"><h3>Per solver</h3><p class="sub">Over the cases a solver ran on at least two '
                    'OSes. "Solved only on" and "failed only on" count cases where one OS stands apart from the rest.</p>'
                    '<div class=table-wrap><table><thead>' + head + "</thead><tbody>" + "".join(rows)
                    + "</tbody></table></div></div>")

        packages = sorted({k["key"][0].split(".", 1)[0] for k in d["rows"]})
        tracks = [t for t in TRACK_ORDER if any(x["key"][1] == t for x in d["rows"])]
        filt = ('<div class="filters">'
                '<label>Difference <select data-filter="kind"><option value="">all</option>'
                '<option value="solved">solved on some OSes only</option>'
                '<option value="iterations">iterations differ</option></select></label>'
                f'<label>Package <select data-filter="package"><option value="">all</option>{"".join(f"<option>{e(p)}</option>" for p in packages)}</select></label>'
                f'<label>Track <select data-filter="track"><option value="">all</option>{"".join(f"<option>{e(t)}</option>" for t in tracks)}</select></label>'
                '</div>')
        kinds = {"solved": "solved on some OSes only", "iterations": "iterations differ"}
        head = "<tr><th>Case</th><th>Solver</th><th>Difference</th>" + "".join(
            f"<th class=num>{e(os_label(o))}</th>" for o in oses) + "</tr>"
        rows = []
        for x in d["rows"]:
            p, t, st, s = x["key"]
            cells = "".join(f'<td class="cell num">{self.os_cell(o, x["cases"].get(o))}</td>' for o in oses)
            note = ' <span class="sub">(scored on some OSes only)</span>' if x["scored_differs"] else ""
            rows.append(f'<tr data-row data-kind="{x["kind"]}" data-package="{e(p.split(".", 1)[0])}" data-track="{e(t)}">'
                        f"<td>{e(p)} · {e(t)} · {e(st)}</td><td>{e(self.labels.get(s, solver_label(s)))}</td>"
                        f"<td><span class='change {'lost' if x['kind'] == 'solved' else 'iterations'}'>{kinds[x['kind']]}</span>{note}</td>"
                        f"{cells}</tr>")
        body.append("<h2>Cases that differ</h2><p class=sub>A case differs when it is verified solved on some OSes and "
                    "not others, or, verified everywhere, its iteration count differs by 2× or more (and at least 5 "
                    "iterations). Each cell links to that case&#39;s problem page in that OS&#39;s run.</p>"
                    + filt + self.state_key() + '<div class="card table-wrap"><table class="matrix"><thead>' + head
                    + "</thead><tbody>" + ("".join(rows) or f"<tr><td colspan={3 + len(oses)}>No case differs between "
                                           "OSes.</td></tr>") + "</tbody></table></div>")
        self.page("os.html", "OS differences", "\n".join(body))

    def os_cell(self, o: str, c: dict | None) -> str:
        if c is None:
            return "–"
        st = cell_state(c)
        it = c.get("iterations")
        text = f"{it}" if it is not None and st in ("verified", "unverified", "failed") else SHORT_LABELS.get(st, "")
        tip = f"{os_label(o)}: {STATE_LABELS[st]} · status {c.get('status')} · iterations {it if it is not None else '–'}"
        href = f"../{o}/problems/{c['problem']}.html"
        return f'<a href="{e(href)}"><span class="state {st}" title="{e(tip)}">{e(text)}</span></a>'

    def os_environment_table(self, oses, envs) -> str:
        """Versions per OS; rows where they differ are marked (pip can resolve differently per OS)."""
        def exe(env, name, key):
            return ((env.get("executables") or {}).get(name) or {}).get(key)

        items = [("Python", lambda v: v.get("python")), ("Platform", lambda v: v.get("platform")),
                 ("Ipopt executable", lambda v: exe(v, "ipopt", "version_output")),
                 ("Pounce build", lambda v: exe(v, "pounce", "resolved_build_id"))]
        names = sorted({k for v in envs.values() for k in (v.get("packages") or {})})
        items += [(n, (lambda n: lambda v: (v.get("packages") or {}).get(n))(n)) for n in names]
        rows = []
        for label, get in items:
            vals = [get(envs[o]) for o in oses]
            if all(v is None for v in vals):
                continue
            diff = label != "Platform" and len({str(v) for v in vals}) > 1
            cls = ' class="differs"' if diff else ""
            rows.append(f"<tr{cls}><td>{e(label)}{' <strong>differs</strong>' if diff else ''}</td>"
                        + "".join(f"<td><code>{e(v if v is not None else 'not installed')}</code></td>" for v in vals) + "</tr>")
        return ('<div class="card"><h3>Versions per OS</h3><p class="sub">An OS difference only means something if the '
                'same versions ran. pip can resolve different versions per OS, and some solvers are not built for '
                'every OS, so rows that differ are marked.</p><div class=table-wrap><table><thead><tr><th>Dependency</th>'
                + "".join(f"<th>{e(os_label(o))}</th>" for o in oses) + "</tr></thead><tbody>" + "".join(rows)
                + "</tbody></table></div></div>")

    # ---------------------------------------------------------------- docs
    def about(self):
        r = self.r
        st = r.results.get("settings", {})
        tracks = st.get("tracks") or list(INIT_TRACKS)
        steps = st.get("steps") or list(STEP_ORDER)
        limit = st.get("time_limit_s")
        rtol, floor, atol = st.get("residual_tol"), st.get("residual_abs_floor"), st.get("residual_abs_tol")
        agree = st.get("agreement_rtol")
        gts = {}
        for p in r.problems:
            gts.setdefault(r.ground_truth(p), []).append(p)
        gt_rows = "".join(f"<tr><td><code>{e(g)}</code></td><td class=num>{len(ps)}</td>"
                          f"<td>{', '.join(e(p) for p in ps)}</td></tr>" for g, ps in gts.items())
        n_cases = len(r.case_keys())
        b = []
        b.append('<p class="sub">The numbers on this page come from this run\'s settings.</p>')
        b.append('<div class="card"><h3>Goal</h3><p>Find solvers and solver settings that solve process-engineering '
                 'flowsheets (WaterTAP, PrOMMiS) that the packages\' own solver fails on, without losing reliability on '
                 'the problems it already solves. Reliability is measured first, then effort (iterations), and wall time '
                 'only where differences are large.</p></div>')
        b.append(f'<div class="tiles">'
                 + "".join(f'<div class="tile"><div class="label">{e(k)}</div><div class="value">{e(v)}</div></div>'
                           for k, v in [("Problems", len(r.problems)), ("Cases per solver", n_cases),
                                        ("Solver configs", len(r.solvers)), ("Solves in this run", len(r.cases)),
                                        ("Time limit per solve", f"{limit:g} s" if limit else "–")]) + "</div>")

        b.append('<h2>1. Problems</h2><div class="card"><p>Each problem is an upstream flowsheet, described by a JSON '
                 'config: how to build and initialize it (following the flowsheet\'s own <code>main()</code>), its square '
                 'simulation, its optimization (decision variables, constraints, objective), the step targets, and the '
                 'key outputs to compare. Small hooks cover logic JSON can\'t express; they stay faithful to the '
                 'upstream code. Flowsheets that can\'t be made to work are listed as excluded on the overview.</p>'
                 '<p>Each problem is built and initialized once. Its initialized state is stored, and '
                 'every case starts from that state, so all solvers start from the same point.</p></div>')

        b.append('<h2>2. Tracks and steps</h2><div class="card"><p>Every problem runs on up to three tracks '
                 f'(square, optimize, cold; this run: {", ".join(e(t) for t in tracks)}). Square and optimize run at '
                 f'{len(steps)} steps ({", ".join(e(s) for s in steps)}), cold at the base step only:</p><ul>'
                 '<li><strong>square</strong>: the flowsheet\'s simulation with zero degrees of freedom.</li>'
                 '<li><strong>optimize</strong>: the flowsheet\'s optimization problem, e.g. minimum levelized cost. '
                 'Some flowsheets have no usable square problem and run this track only.</li>'
                 '<li><strong>cold</strong>: the square/base problem solved from an uninitialized point: every free '
                 'variable starts where the flowsheet\'s build and setup steps leave it (base step only). It is scored against the initialized-start solution '
                 'and reported on the <a href="cold.html">Cold start</a> page, apart from the other tracks.</li>'
                 '<li><strong>base</strong> solves the problem as written, from the initialized state.</li>'
                 '<li><strong>small / medium / large</strong> move one key design parameter (water recovery, feed '
                 'flow, an effluent target, an acid strength...) further from the base value, starting from the solved '
                 'base point, the way sweeps and design studies use these models. The large steps are meant to be '
                 'hard.</li></ul>'
                 f'<p>One case is one (problem, track, step). This run has {n_cases} cases, each solved by every '
                 f'solver config.</p></div>')

        b.append(f'<h2>3. One solve</h2><div class="card"><ol>'
                 '<li>A fresh subprocess loads the stored starting state (initialized, or solved base for a step) and '
                 'applies the case: the step value and the track\'s fixes, constraints and objective.</li>'
                 f'<li>The solver config runs with a limit of {e(f"{limit:g}") if limit else "–"} s, passed to the solver '
                 'and enforced on the subprocess. A crash or hang affects only that case.</li>'
                 '<li>The worker records the status, iterations, times, the full solver log (linked from the problem '
                 'pages) and the options the solver reports it actually used.</li>'
                 '<li>The <strong>options check</strong> compares those options with the expected table for the config '
                 '(see <a href="solvers.html">Solvers</a>). A mismatch is flagged, so an upstream default change can\'t '
                 'move results silently.</li>'
                 '<li>The solution is <strong>verified</strong> independently, then <strong>scored</strong>.</li>'
                 '</ol></div>')

        b.append(f'<h2>4. Verification</h2><div class="card"><p>A solver saying it succeeded doesn\'t count. After '
                 'the solution is loaded into the model, every constraint and bound is checked on the unscaled model '
                 '(PyNumero). A constraint passes if either measure of its violation is small enough:</p><ul>'
                 f'<li><strong>Relative residual</strong>: violation ÷ max({e(floor)}, |bound|, the largest term '
                 '|J<sub>ij</sub>·x<sub>j</sub>|).</li>'
                 '<li><strong>Scaled residual</strong>: violation ÷ max |J<sub>ij</sub> / s<sub>j</sub>|, with '
                 's<sub>j</sub> the variable\'s IDAES scaling factor: the residual in the model\'s own scaled '
                 'variables.</li></ul>'
                 f'<p>The tolerance is {e(rtol)}; violations under {e(atol)} count as zero. A case is '
                 '<strong>verified solved</strong> when the solver returned a solution and every constraint and bound '
                 'passes.'
                 + (f' Key outputs are also compared with the reference solution (relative tolerance {e(agree)}) to '
                    'flag a different local optimum.' if agree else "") + '</p></div>')

        b.append('<h2>5. Ground truth and scoring</h2><div class="card"><p>Each problem has a '
                 '<strong>ground truth</strong>: the solver its own package solves it with. It must solve the base cases '
                 'directly, or the problem is fixed or excluded rather than counted against other solvers.</p>'
                 '<div class="table-wrap"><table><thead><tr><th>Ground truth</th><th class=num>Problems</th>'
                 f'<th></th></tr></thead><tbody>{gt_rows}</tbody></table></div>'
                 '<p>Step cases only need to be <strong>feasible in practice</strong>. The evidence, in order: the ground '
                 'truth solves it directly; it reaches it by <strong>continuation</strong> (adaptive substeps from the '
                 'base point); or any solver in the run reaches a verified solution. A case with no evidence is '
                 '<strong>unscored</strong>: no solver is counted on it.</p>'
                 '<p>A <strong>hard case</strong> is a scored case the ground truth fails directly. The benchmark looks '
                 'for solvers that solve them: see <a href="hard.html">Hard cases</a>. A solver isn\'t scored on the hard '
                 'cases of problems it is the ground truth for.</p></div>')

        b.append(f'<h2>6. Reading the results</h2><div class="card"><ul>'
                 '<li><strong>Reliability first</strong>: verified-solved counts and rates (Overview, Step robustness, '
                 'Hard cases).</li>'
                 '<li><strong>Iterations second</strong>: deterministic on a platform and comparable between runs '
                 '(performance profiles, Results matrix).</li>'
                 '<li><strong>Wall time last</strong>: see the caveat below.</li>'
                 '<li><strong>Paired comparisons</strong> (Presolve &amp; scaling) show what presolve or WaterTAP '
                 'scaling changes within one solver family.</li></ul>'
                 f'<div class="caveat">{TIMING_CAVEAT}</div></div>')

        b.append('<h2>7. Schedule and history</h2><div class="card"><p>The benchmark runs on GitHub Actions on the '
                 'first of every second month, with the latest releases of every package and solver, one job per '
                 'problem and operating system. Linux, macOS and Windows are separate runs, each scored against its own '
                 'ground truth and never pooled; the switch in the header moves between them, and '
                 '<a href="os.html">OS differences</a> lists the cases whose outcome differs between them. Each '
                 'run\'s results, environment and logs are stored on the repository\'s <code>data</code> branch. '
                 'The <a href="changes.html">Changes</a> page compares this run with the same OS\'s previous one and tags each '
                 'change with the version updates that could explain it; <a href="trends.html">Trends</a> follows the '
                 'solved rates over time. Exact versions are on <a href="environment.html">Environment</a>.</p></div>')
        self.page("about.html", "How it works", "".join(b))

    def solvers_page(self):
        from .docs import FAMILY_NOTES, OPTION_NOTES, VARIANT_NOTES, WRITER_NOTES
        from pse_nlp_benchmarker.solvers.base import INSTRUMENTATION_OPTIONS

        r = self.r
        skip = set(INSTRUMENTATION_OPTIONS) | {"time_limit"}
        by_solver: dict[str, list] = {}
        for c in r.cases:
            by_solver.setdefault(c["solver"], []).append(c)
        gt_of: dict[str, list] = {}
        for p in r.problems:
            gt_of.setdefault(r.ground_truth(p), []).append(p)

        def rep(cases):  # a case whose recorded options can stand for the config
            withopt = [c for c in cases if (c.get("options") or {}).get("effective")]
            ok = [c for c in withopt if (c.get("options_check") or {}).get("ok")]
            return (ok or withopt or cases or [None])[0]

        fams: dict[str, list] = {}
        for s in r.solvers:
            fams.setdefault(family_and_variant(s)[0], []).append(s)
        order = sorted(fams, key=solver_sort_key)

        b = ['<p class="sub">Every solver config in this run. A config is a solver, an interface and a fixed set of '
             'options. The tables show what the run recorded: the options each solver reported using, the writer '
             'settings, the linear solver, and how many solves passed the options check. Logging and time-limit '
             'options are left out.</p>']
        vrows = "".join(f"<tr><td>{e(VARIANT_LABELS[v])}</td><td>{VARIANT_NOTES[v][0]}</td><td>{VARIANT_NOTES[v][1]}</td></tr>"
                        for v in VARIANTS)
        b.append('<div class="card"><h3>Naming and variants</h3><p>Most families come in three variants, so the site can '
                 'pair them and show what presolve or scaling changes on its own:</p><div class="table-wrap"><table>'
                 f'<thead><tr><th>Variant</th><th>Id</th><th>What changes</th></tr></thead><tbody>{vrows}</tbody>'
                 '</table></div><p>Shared by every config: the same starting point, the same verification, the same '
                 'time limit, and tolerances of 1e-8. Only linear solvers shipped with the solver as installed are '
                 'used.</p></div>')
        b.append('<div class="card"><h3>Families</h3><div class="table-wrap"><table><thead><tr><th>Family</th>'
                 '<th>Configs</th><th>Interface</th></tr></thead><tbody>'
                 + "".join(f'<tr><td><span class="key-rect s{self.slots_fam.get(f, 0)}"></span> '
                           f'<a href="#fam-{e(f)}">{e(family_label(f))}</a></td><td class=num>{len(fams[f])}</td>'
                           f'<td>{(FAMILY_NOTES.get(f) or FAMILY_NOTES.get(f.partition("+")[0], ("–",)))[0]}</td></tr>'
                           for f in order)
                 + "</tbody></table></div></div>")

        for f in order:
            base_fam, _, tag = f.partition("+")
            iface, what, why = FAMILY_NOTES.get(f) or FAMILY_NOTES.get(base_fam, ("–", "", ""))
            if tag:
                v = next((c.get("variant") for s in fams[f] for c in by_solver.get(s, []) if c.get("variant")), None) or {}
                changed = ", ".join(f"<code>{e(k)}={e(x)}</code>" for k, x in (v.get("overrides") or {}).items())
                what = (f"Option variant <code>{e(tag)}</code> of {e(family_label(base_fam))} (sweep "
                        f"<code>{e(v.get('sweep', '?'))}</code>), promoted to the monthly run. Options changed: "
                        f"{changed or '–'}. {e(v.get('description', ''))} " + what)
            rows, details = [], []
            for s in sorted(fams[f], key=lambda s: VARIANTS.index(family_and_variant(s)[1])):
                cases = by_solver.get(s, [])
                c = rep(cases)
                opts = (c or {}).get("options") or {}
                info = (c or {}).get("solver_info") or {}
                wc = opts.get("writer_config")
                checked = [x for x in cases if (x.get("options_check") or {}).get("checked")]
                n_ok = sum(bool(x["options_check"].get("ok")) for x in checked)
                ver = " ".join(str(v) for v in (info.get("name"), info.get("version")) if v)
                presolve = "on" if (wc or {}).get("linear_presolve") else "off"
                gt = gt_of.get(s)
                rows.append(
                    f"<tr><td><code>{e(s)}</code>{' <span class=sub>(ground truth: ' + str(len(gt)) + ' problems)</span>' if gt else ''}</td>"
                    f"<td>{e(info.get('linear_solver') or '–')}</td><td>{e(opts.get('scaling_mode') or '–')}</td>"
                    f"<td>{presolve if wc is not None else 'n/a'}</td><td>{e(ver or '–')}</td>"
                    f"<td class=num>{n_ok}/{len(checked)}</td></tr>")
                eff = {k: v for k, v in (opts.get("effective") or {}).items() if k not in skip}
                orow = "".join(f"<tr><td><code>{e(k)}</code></td><td><code>{e(v)}</code></td>"
                               f"<td class=sub>{e(OPTION_NOTES.get(k, ''))}</td></tr>" for k, v in sorted(eff.items()))
                wrow = "".join(f"<tr><td><code>{e(k)}</code></td><td><code>{e(v)}</code></td>"
                               f"<td class=sub>{e(WRITER_NOTES.get(k, ''))}</td></tr>" for k, v in (wc or {}).items())
                extra = ""
                if info.get("method"):
                    extra += f"<p class=sub>Method reported: {e(info['method'])}</p>"
                if info.get("subproblem_solvers"):
                    extra += f"<p class=sub>Subproblem solvers: {e(', '.join(info['subproblem_solvers']))}</p>"
                if gt:
                    extra += f"<p class=sub>Ground truth for: {e(', '.join(gt))}</p>"
                details.append(f"<details><summary>Options used by <code>{e(s)}</code></summary>{extra}"
                               "<div class=table-wrap><table><thead><tr><th>Option</th><th>Value</th><th></th></tr></thead>"
                               f"<tbody>{orow or '<tr><td colspan=3>not recorded</td></tr>'}</tbody></table></div>"
                               + (f"<div class=table-wrap><table><thead><tr><th>NL writer</th><th>Value</th><th></th></tr>"
                                  f"</thead><tbody>{wrow}</tbody></table></div>" if wrow else "")
                               + "</details>")
            b.append(f'<div class="card" id="fam-{e(f)}"><h3><span class="key-rect s{self.slots_fam.get(f, 0)}"></span> '
                     f'{e(family_label(f))}</h3><p><strong>Interface:</strong> {iface}</p><p>{what}</p>'
                     f'<p><strong>What it tests:</strong> {why}</p>'
                     '<div class="table-wrap"><table><thead><tr><th>Config</th><th>Linear solver</th><th>Scaling</th>'
                     '<th>Presolve</th><th>Version</th><th class=num>Options check</th></tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div>{"".join(details)}</div>')
        b.append('<p class="sub">Options check: solves whose reported options matched the expected table, out of the '
                 'solves where options were captured. Scaling: <code>user-scaling+jacobian</code> is WaterTAP\'s wrapper, '
                 '<code>gradient-based</code> the solver\'s own, <code>user-jacobian</code> the WaterTAP factors '
                 'reproduced for the v2 interface.</p>')
        self.page("solvers.html", "Solvers", "".join(b))

    def environment(self):
        env = self.r.results.get("environment", {})
        settings = self.r.results.get("settings", {})
        pk = "".join(f"<tr><td>{e(k)}</td><td>{e(v or 'not installed')}</td></tr>" for k, v in env.get("packages", {}).items())
        ex = "".join(f"<tr><td>{e(k)}</td><td><code>{e(json.dumps(v, default=str))}</code></td></tr>"
                     for k, v in (env.get("executables") or {}).items())
        st = "".join(f"<tr><td>{e(k)}</td><td><code>{e(json.dumps(v))}</code></td></tr>" for k, v in settings.items())
        plat = "".join(f"<tr><td>{e(k)}</td><td>{e(env.get(k))}</td></tr>"
                       for k in ("platform", "machine", "processor", "cpu_count", "python", "git_sha", "captured_at"))
        body = ("<div class='grid-2'><div class='card'><h3>Packages</h3><table><tbody>" + pk + "</tbody></table></div>"
                "<div class='card'><h3>Platform</h3><table><tbody>" + plat + "</tbody></table></div></div>"
                "<div class='card'><h3>Executables</h3><table><tbody>" + ex + "</tbody></table></div>"
                "<div class='card'><h3>Run settings</h3><table><tbody>" + st + "</tbody></table></div>"
                '<p class="sub"><a href="data/results.json">results.json</a> (the full run data this site was built from)</p>')
        self.page("environment.html", "Environment", body)


def build_site(results, out_dir: str | Path, history: str | Path | None = None,
               sweeps: str | Path | None = None) -> Path:
    """Build the site from one results directory (or results.json) per OS. Returns the
    root index.html.

    Every run gets its own complete site in ``<out_dir>/<os>/``; the root page redirects
    to Linux (the neutral default) or the first OS present. Two runs from the same OS
    are refused: OS runs are shown side by side, never pooled.

    ``history``: a directory of earlier runs (the data branch's ``results/``) for the
    changes and trends pages; each OS reads only its own earlier runs. Runs from this
    run's month or later are ignored (a re-run of a month replaces it).

    ``sweeps``: a directory of stored sweep runs (the data branch's ``results/sweeps/``)
    for the Options page.
    """
    from .data import load_sweep_runs
    from pse_nlp_benchmarker.environment import OS_ORDER
    from pse_nlp_benchmarker.versions import load_history, run_month

    paths = [Path(results)] if isinstance(results, (str, Path)) else [Path(x) for x in results]
    runs = {}
    for path in paths:
        report = load_results(path)
        if report.os in runs:
            raise SystemExit(f"two runs from the same OS ({report.os}): {runs[report.os][1]} and {path}")
        runs[report.os] = (report, path if path.is_dir() else path.parent)
    oses = sorted(runs, key=lambda o: (OS_ORDER.index(o) if o in OS_ORDER else len(OS_ORDER), o))
    os_runs = {o: runs[o][0] for o in oses}
    out = Path(out_dir)
    sweep_runs = load_sweep_runs(sweeps)
    for o in oses:
        report, results_dir = runs[o]
        hist = load_history(history, before=run_month(report.results), os_id=o) if history else []
        SiteBuilder(report, out / o, results_dir, history=hist, os_runs=os_runs, sweep_runs=sweep_runs).build()
    default = "linux" if "linux" in oses else oses[0]
    index = out / "index.html"
    index.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>PSE NLP Benchmark</title>
<meta http-equiv="refresh" content="0; url={default}/index.html"></head>
<body><p>Results by operating system: {" · ".join(f'<a href="{o}/index.html">{html.escape(os_label(o))}</a>' for o in oses)}</p></body></html>
""", encoding="utf-8")
    return index
