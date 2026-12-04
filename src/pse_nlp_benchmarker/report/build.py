"""Build the static report site from a results directory (``pse-bench report``).

    site/
      index.html          overview: solved counts, performance profiles, timing caveat
      about.html          how the benchmark runs: tracks, steps, verification, scoring
      solvers.html        every solver config: interface, scaling, presolve, options used
      steps.html          step robustness: solved rate vs step size
      presolve.html       paired effect of presolve and of WaterTAP scaling, per family
      retries.html        Pounce internal retries
      matrix.html         problem x case x solver states, with filters
      problems/<id>.html  per-problem detail tables with log links
      changes.html        changes since the previous run: versions, solved counts, cases
      trends.html         verified-solved rate per solver over runs, version markers
      environment.html    versions, settings, executables
      logs/...            solver logs copied from the run
      assets/             style.css, app.js
      data/results.json   the results file the site was built from

Every chart has a table with the same numbers (the hover layer never gates a value).
"""

from __future__ import annotations

import html
import json
import shutil
from importlib import resources
from pathlib import Path

from . import svg
from .data import (
    GROUND_TRUTH,
    STEP_ORDER,
    VARIANT_LABELS,
    VARIANTS,
    Report,
    cell_state,
    family_and_variant,
    family_label,
    family_slots,
    load_results,
    package_label,
    solver_sort_key,
    package_of,
)

NAV = [
    ("index.html", "Overview"),
    ("about.html", "How it works"),
    ("solvers.html", "Solvers"),
    ("steps.html", "Step robustness"),
    ("presolve.html", "Presolve & scaling"),
    ("hard.html", "Hard cases"),
    ("retries.html", "Pounce retries"),
    ("matrix.html", "Results matrix"),
    ("changes.html", "Changes"),
    ("trends.html", "Trends"),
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


class SiteBuilder:
    def __init__(self, report: Report, out_dir: Path, results_dir: Path | None, history: list | None = None):
        """``history``: earlier runs ``[(month, results)]``, oldest first (``versions.load_history``)."""
        self.r = report
        self.history = list(history or [])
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
        doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · PSE NLP Benchmark</title>
<link rel="stylesheet" href="{up}assets/style.css"></head>
<body>
<header class="site"><h1>PSE NLP Benchmark</h1><nav>{nav}</nav>
<span class="sub">run {e(run.get("run_id"))} · {e(run.get("started_at"))}</span></header>
<main>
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
        self.retries()
        self.matrix()
        self.problem_pages()
        self.changes()
        self.trends()
        self.environment()
        return self.out / "index.html"

    def copy_logs(self) -> dict:
        links = {}
        if self.results_dir is None:
            return links
        for c in self.r.cases:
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
        scored = [c for c in r.cases if c.get("scored") is not False]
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

        # verified-solved rate per package (the main results table)
        body.append(self.package_table(order, packages))

        # charts: one block per scope (all problems, then each package), switched by one selector
        scopes = ["all"] + (packages if len(packages) > 1 else [])
        if len(scopes) > 1:
            opts = "".join(f'<option value="{e(s)}">{e("All problems" if s == "all" else package_label(s))}</option>'
                           for s in scopes)
            body.append('<div class="filters"><label>Problems <select data-package-select>' + opts + "</select></label>"
                        '<span class="sub">Switches the solved-rate chart and the performance profiles below.</span>'
                        "</div>")
        for scope in scopes:
            pkg = None if scope == "all" else scope
            body.append(f'<div data-scope="{e(scope)}">' + self.overview_charts(order, pkg, scope) + "</div>")
        self.page("index.html", "Overview", "\n".join(body))

    def packages_sorted(self) -> list[str]:
        return sorted(self.r.packages, key=lambda p: package_label(p).lower())

    def overview_charts(self, order, package: str | None, scope: str) -> str:
        """Solved-rate bars and the performance profiles, over all problems or one package."""
        r = self.r
        where = "all problems" if package is None else f"{package_label(package)} problems"
        summ = {x["solver"]: x for x in r.solved_summary(package)}
        ordered = [summ[x["solver"]] for x in order]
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
               '<p class="sub">Scored solves only: cases where the ground truth reached a verified solution.</p>'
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
        r = self.r
        bk = r.by_key()
        rows = []
        for pid in r.problems:
            keys = [k for k in r.case_keys() if k[0] == pid]
            size = next((c.get("size") for k in keys for c in bk[k].values() if c.get("size")), None) or {}
            tracks = sorted({k[1] for k in keys}, key=lambda t: ("square", "optimize").index(t) if t in ("square", "optimize") else 9)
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

    def package_table(self, order, packages) -> str:
        """Verified-solved rate per solver config for each flowsheet package, then over all problems.

        The best rate in each package column is bold, so it reads where a solver excels or
        struggles; each cell also gives verified / scored solves.
        """
        r = self.r
        per = {p: {x["solver"]: x for x in r.solved_summary(p)} for p in packages}
        allx = {x["solver"]: x for x in order}
        cols = [(p, per[p]) for p in packages] + ([("all", allx)] if len(packages) > 1 else [])
        best = {}
        for p, d in cols:
            rates = [y["rate"] for y in d.values() if y["n"]]
            best[p] = max(rates) if rates else None

        def cell(y, p):
            if not y or not y["n"]:
                return "<td class=num>–</td>"
            strong = best[p] is not None and y["rate"] is not None and abs(y["rate"] - best[p]) < 1e-12
            rate = f"<strong>{pct(y['rate'])}</strong>" if strong else pct(y["rate"])
            return f"<td class=num>{rate} <span class=sub>{y['verified']}/{y['n']}</span></td>"

        n_prob = {p: sum(1 for q in r.problems if package_of(q) == p) for p in packages}
        head = "".join(f"<th class=num>{e(package_label(p))}<br><span class=sub>{n_prob[p]} problems</span></th>"
                       for p in packages)
        if len(packages) > 1:
            head += f"<th class=num>All<br><span class=sub>{len(r.problems)} problems</span></th>"
        rows = []
        for x in order:
            s = x["solver"]
            rows.append(f"<tr><td><span class='key-rect s{self.slots.get(s, 0)}'></span> {e(self.labels[s])}</td>"
                        f"<td><code>{e(s)}</code></td>" + "".join(cell(d.get(s), p) for p, d in cols) + "</tr>")
        note = ""
        if "ipopt-idaes" in allx:
            rtol = (r.results.get("settings") or {}).get("residual_tol") or 1e-6
            note = ('<p class="key-note"><strong>Tolerances differ for ipopt-idaes.</strong> It runs IDAES '
                    "<code>get_solver()</code> as shipped: Ipopt stops at <code>tol=1e-6</code> and "
                    "<code>constr_viol_tol=1e-4</code> (Ipopt's default) within 200 iterations. Every other config uses "
                    "<code>tol</code> and <code>constr_viol_tol</code> of 1e-8 and 3000 iterations. Every solution, "
                    f"whatever the solver's own tolerance, must pass the same independent residual check ({rtol:g}) to "
                    "count as verified, but ipopt-idaes can stop earlier on points the stricter configs keep "
                    'iterating on. See <a href="solvers.html#fam-ipopt-idaes">Solvers</a>.</p>')
        return ('<div class="card"><h3>Verified-solved rate by package</h3>'
                '<p class="sub">Share of scored solves (cases where the ground truth reached a verified solution) that '
                'each solver config verified, per flowsheet package. The best rate in each column is bold. Packages '
                'differ in size and difficulty, so compare a solver across columns, and solvers within one column. '
                'The Results matrix filters by package.</p>'
                '<div class=table-wrap><table><thead><tr><th>Solver</th><th>Config</th>'
                f'{head}</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>" + note + "</div>")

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
                'variant needed fewer iterations. WaterTAP-scaling rows are expected to track ipopt-watertap '
                'closely (PLAN.md section 4).</p>'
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
                 'or another solver reaches a verified solution. These are the cases where a better solver shows. '
                 'Solutions are compared with the continuation solution when there is one.</p>')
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
        r = self.r
        bk = r.by_key()
        solvers = sorted(r.solvers, key=solver_sort_key)
        packages = sorted({p.split(".", 1)[0] for p in r.problems})
        filt = ('<div class="filters">'
                f'<label>Package <select data-filter="package"><option value="">all</option>{"".join(f"<option>{e(p)}</option>" for p in packages)}</select></label>'
                f'<label>Problem <select data-filter="problem"><option value="">all</option>{"".join(f"<option>{e(p)}</option>" for p in r.problems)}</select></label>'
                '<label>Track <select data-filter="track"><option value="">all</option><option>square</option><option>optimize</option></select></label>'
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
        r = self.r
        bk = r.by_key()
        for pid in r.problems:
            keys = [k for k in r.case_keys() if k[0] == pid]
            sizes = [c.get("size") for k in keys for c in bk[k].values() if c.get("size")]
            size = sizes[0] if sizes else {}
            parts = [f'<p class="sub">{e(pid)} · {len(keys)} cases · model size {e(size.get("n_vars"))} variables, '
                     f'{e(size.get("n_cons"))} constraints, {e(size.get("nnz_jac"))} Jacobian nonzeros '
                     f'(square base problem)</p>', self.state_key()]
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
        """Changes since the previous run in the history (PLAN.md M8)."""
        from pse_nlp_benchmarker.versions import ITER_RTOL, result_diff

        if not self.history:
            body = ('<div class="card">No earlier run in the history, so there is nothing to compare with yet. '
                    'From the second monthly run on, this page lists what changed since the previous one.</div>')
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
            body = ('<div class="card">Only one run so far. Trends appear from the second monthly run on: the '
                    'verified-solved rate of each solver config per month, with a marker where versions changed.</div>')
            self.page("trends.html", "Trends", body)
            return
        marks = [(m["index"], "versions changed") for m in t["markers"]]
        body = ['<p class="sub">Verified-solved rate per solver config over monthly runs (scored cases only). Dashed '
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

    # ---------------------------------------------------------------- docs
    def about(self):
        r = self.r
        st = r.results.get("settings", {})
        tracks = st.get("tracks") or ["square", "optimize"]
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
        b.append(f'<p class="sub">This page summarizes how a run works. Numbers on it come from this run\'s settings. '
                 f'The full design is in <a href="https://github.com/avdudchenko/pse_nlp_benchmarker/blob/main/PLAN.md">'
                 f'PLAN.md</a>.</p>')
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
                 '<p>Each problem is built and initialized <strong>once</strong>. Its initialized state is stored, and '
                 'every case starts from that state, so all solvers start from the same point.</p></div>')

        b.append(f'<h2>2. Tracks and steps</h2><div class="card"><p>Every problem runs on up to {len(tracks)} '
                 f'tracks ({", ".join(e(t) for t in tracks)}), each at {len(steps)} steps '
                 f'({", ".join(e(s) for s in steps)}):</p><ul>'
                 '<li><strong>square</strong>: the flowsheet\'s simulation with zero degrees of freedom.</li>'
                 '<li><strong>optimize</strong>: the flowsheet\'s optimization problem, e.g. minimum levelized cost. '
                 'Some flowsheets have no usable square problem and run this track only.</li>'
                 '<li><strong>base</strong> solves the problem as written, from the initialized state.</li>'
                 '<li><strong>small / medium / large</strong> move one key design parameter (water recovery, feed '
                 'flow, an effluent target, an acid strength...) further from the base value, starting from the solved '
                 'base point. That is how these models are used in sweeps and design studies, and the large steps are '
                 'meant to be hard.</li></ul>'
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
                 '<p>A <strong>hard case</strong> is a scored case the ground truth fails directly. Those are what the '
                 'benchmark is looking for: see <a href="hard.html">Hard cases</a>. A solver isn\'t scored on the hard '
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
                 'first of every month, with the latest releases of every package and solver, one job per problem. '
                 'Each month\'s results, environment and logs are stored on the repository\'s <code>data</code> branch. '
                 'The <a href="changes.html">Changes</a> page compares this run with the previous one and tags each '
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
                           f'<td>{FAMILY_NOTES.get(f, ("–",))[0]}</td></tr>' for f in order)
                 + "</tbody></table></div></div>")

        for f in order:
            iface, what, why = FAMILY_NOTES.get(f, ("–", "", ""))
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


def build_site(results: str | Path, out_dir: str | Path, history: str | Path | None = None) -> Path:
    """Build the site for a results directory (or results.json). Returns index.html.

    ``history``: a directory of earlier runs (``YYYY-MM/results.json``, the data
    branch's ``results/``) for the changes and trends pages. Runs from this run's month
    or later are ignored (a re-run of a month replaces it).
    """
    from pse_nlp_benchmarker.versions import load_history, run_month

    results = Path(results)
    report = load_results(results)
    results_dir = results if results.is_dir() else results.parent
    hist = load_history(history, before=run_month(report.results)) if history else []
    return SiteBuilder(report, Path(out_dir), results_dir, history=hist).build()
