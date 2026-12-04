"""Inline-SVG chart primitives (no JS chart library: the site works offline and from
file://, and the output is deterministic for snapshot tests).

Mark specs follow the dataviz method:

* lines are 2px with round joins;
* markers are >= 8px, hollow (surface fill, 2px series-color outline), with one
  shape per solver family (``SHAPES``, by palette slot), so overlapping lines of
  different families stay distinguishable: identical results draw different shapes
  on the same point instead of hiding each other;
* bars are <= 24px thick, with a 4px rounded data end and a square baseline;
* gridlines and axes are 1px hairlines.

Colors are CSS custom properties (``--series-N``) defined in ``style.css`` for light
and dark mode. Text always uses text tokens, never a series color. Each chart embeds
its data as JSON (``data-chart``) for the hover layer in ``app.js``. The same values
are also printed in a table under the chart, so the tooltip never gates anything.
"""

from __future__ import annotations

import html
import json
import math

W, H = 640, 300
M = {"l": 52, "r": 16, "t": 12, "b": 40}


# marker shape per palette slot (slot 0 is the fallback)
SHAPES = ("circle", "circle", "square", "triangle", "diamond", "triangle-down", "cross", "plus", "hexagon", "star")
MAX_PROFILE_MARKERS = 10


def marker(slot: int, x: float, y: float, r: float = 4.5) -> str:
    """One marker of the family's shape (``SHAPES[slot]``), centered at (x, y)."""
    shape = SHAPES[slot % len(SHAPES)]
    cls = f'class="mk s{slot}"'
    if shape == "circle":
        return f'<circle {cls} cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>'
    if shape == "square":
        a = r * 0.9
        return f'<rect {cls} x="{x - a:.1f}" y="{y - a:.1f}" width="{2 * a:.1f}" height="{2 * a:.1f}"/>'
    if shape == "cross":
        a = r
        return (f'<path {cls} d="M{x - a:.1f},{y - a:.1f}L{x + a:.1f},{y + a:.1f}M{x - a:.1f},{y + a:.1f}'
                f'L{x + a:.1f},{y - a:.1f}"/>')
    if shape == "plus":
        a = r * 1.1
        return f'<path {cls} d="M{x - a:.1f},{y:.1f}H{x + a:.1f}M{x:.1f},{y - a:.1f}V{y + a:.1f}"/>'
    if shape == "hexagon":
        a = r * 1.1
        pts = [(x + a * math.cos(math.radians(60 * i)), y + a * math.sin(math.radians(60 * i))) for i in range(6)]
        return f'<polygon {cls} points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}"/>'
    if shape == "star":
        a, b = r * 1.35, r * 0.6
        pts = [(x + (a if i % 2 == 0 else b) * math.sin(math.radians(36 * i)),
                y - (a if i % 2 == 0 else b) * math.cos(math.radians(36 * i))) for i in range(10)]
        return f'<polygon {cls} points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}"/>'
    if shape == "diamond":
        a = r * 1.25
        pts = [(x, y - a), (x + a, y), (x, y + a), (x - a, y)]
    elif shape == "triangle":
        a = r * 1.25
        pts = [(x, y - a), (x + a * 0.95, y + a * 0.7), (x - a * 0.95, y + a * 0.7)]
    else:  # triangle-down
        a = r * 1.25
        pts = [(x, y + a), (x + a * 0.95, y - a * 0.7), (x - a * 0.95, y - a * 0.7)]
    return f'<polygon {cls} points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in pts)}"/>'


def _thin(points: list, n: int) -> list:
    """At most n points, evenly spread over the list (always keeping the last)."""
    if len(points) <= n:
        return list(points)
    idx = sorted({round(i * (len(points) - 1) / (n - 1)) for i in range(n)})
    return [points[i] for i in idx]


def _esc(s) -> str:
    return html.escape(str(s), quote=True)


def _fmt(v, pct=False):
    if v is None:
        return "–"
    return f"{v * 100:.0f}%" if pct else (f"{v:g}" if isinstance(v, float) else str(v))


class _XLog:
    def __init__(self, lo, hi, x0, x1):
        self.lo, self.hi, self.x0, self.x1 = math.log10(lo), math.log10(hi), x0, x1

    def __call__(self, v):
        return self.x0 + (math.log10(v) - self.lo) / (self.hi - self.lo) * (self.x1 - self.x0)


class _XCat:
    def __init__(self, cats, x0, x1):
        self.cats, self.x0, self.x1 = list(cats), x0, x1
        self.step = (x1 - x0) / max(1, len(self.cats) - 1) if len(self.cats) > 1 else 0

    def __call__(self, i):
        return self.x0 + i * self.step if len(self.cats) > 1 else (self.x0 + self.x1) / 2


def _y(v, y0, y1):  # v in [0, 1]
    return y1 - v * (y1 - y0)


def _log_ticks(hi):
    """1, 2, 5, 10, 20, 50, ... up to hi."""
    out, v = [], 1.0
    while v <= hi * 1.0001:
        for mant in (1, 2, 5):
            t = v * mant
            if t <= hi * 1.0001:
                out.append(t)
        v *= 10
    return sorted(set(out))


def _axes(x_ticks, y_ticks, x0, x1, y0, y1, x_label, y_label):
    parts = []
    for yv, txt in y_ticks:
        y = _y(yv, y0, y1)
        parts.append(f'<line class="grid" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{_esc(txt)}</text>')
    parts.append(f'<line class="axis" x1="{x0}" x2="{x1}" y1="{y1}" y2="{y1}"/>')
    for x, txt in x_ticks:
        parts.append(f'<text class="tick" x="{x:.1f}" y="{y1 + 18}" text-anchor="middle">{_esc(txt)}</text>')
    parts.append(f'<text class="axis-title" x="{(x0 + x1) / 2:.1f}" y="{H - 4}" text-anchor="middle">{_esc(x_label)}</text>')
    parts.append(f'<text class="axis-title" x="12" y="{(y0 + y1) / 2:.1f}" text-anchor="middle" '
                 f'transform="rotate(-90 12 {(y0 + y1) / 2:.1f})">{_esc(y_label)}</text>')
    return parts


def legend(items) -> str:
    """items: [(label, slot, kind)] with kind 'line' | 'rect'."""
    out = ['<ul class="legend">']
    for label, slot, kind in items:
        if kind == "line":  # line + the family's marker shape, as drawn in the chart
            key = (f'<svg class="key-mark" viewBox="0 0 24 14" aria-hidden="true">'
                   f'<path class="line s{slot}" d="M1,7H23"/>{marker(slot, 12, 7, 4)}</svg>')
        else:
            key = f'<span class="key-rect s{slot}"></span>'
        out.append(f'<li>{key}{_esc(label)}</li>')
    out.append("</ul>")
    return "".join(out)


def profile_chart(chart_id: str, profile: dict, labels: dict, slots: dict, x_label: str) -> str:
    """Step-function performance profile, log-x (tau), y = fraction of cases."""
    x0, x1, y0, y1 = M["l"], W - M["r"], M["t"], H - M["b"]
    hi = max(2.0, profile["tau_max"])
    sx = _XLog(1.0, hi, x0, x1)
    x_ticks = [(sx(t), f"{t:g}") for t in _log_ticks(hi)]
    y_ticks = [(v, f"{v * 100:.0f}%") for v in (0, 0.25, 0.5, 0.75, 1.0)]
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{chart_id}-t">', f'<title id="{chart_id}-t">{_esc(x_label)}</title>']
    parts += _axes(x_ticks, y_ticks, x0, x1, y0, y1, x_label, "cases solved within τ")
    series_json = []
    for s, d in profile["series"].items():
        slot = slots.get(s, 0)
        pts = d["points"]
        path, prev_y = [], None
        for i, (tau, rho) in enumerate(pts):
            x, y = sx(min(tau, hi)), _y(rho, y0, y1)
            if i == 0:
                path.append(f"M{x:.1f},{y:.1f}")
            else:
                path.append(f"H{x:.1f}V{y:.1f}")
            prev_y = y
        path.append(f"H{x1:.1f}")
        parts.append(f'<path class="line s{slot}" d="{" ".join(path)}" data-series="{_esc(s)}"/>')
        corners = [(sx(min(tau, hi)), _y(rho, y0, y1)) for tau, rho in pts]
        for x, y in _thin(corners, MAX_PROFILE_MARKERS - 1) + [(x1, _y(pts[-1][1], y0, y1))]:
            parts.append(marker(slot, x, y))
        series_json.append({"id": s, "label": labels.get(s, s), "slot": slot, "points": pts, "n": d["n"]})
    parts.append(f'<line class="crosshair" x1="0" x2="0" y1="{y0}" y2="{y1}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}"/>')
    parts.append("</svg>")
    data = {"type": "profile", "x0": x0, "x1": x1, "logLo": 0.0, "logHi": math.log10(hi), "series": series_json}
    return (f'<div class="chart" id="{chart_id}" data-chart="{_esc(json.dumps(data))}">' + "".join(parts) +
            legend([(x["label"], x["slot"], "line") for x in series_json]) + "</div>")


def category_lines(chart_id: str, cats: list[str], series: dict, labels: dict, slots: dict,
                   x_label: str, y_label: str, annotations: list | None = None) -> str:
    """Lines over ordered categories (e.g. step size), y in [0, 1] shown as percent.

    ``annotations``: ``[(category index, label)]`` drawn as dashed vertical rules with a
    short label (e.g. "versions changed" on the trend chart)."""
    x0, x1, y0, y1 = M["l"] + 8, W - M["r"] - 8, M["t"], H - M["b"]
    sx = _XCat(cats, x0, x1)
    x_ticks = [(sx(i), c) for i, c in enumerate(cats)]
    y_ticks = [(v, f"{v * 100:.0f}%") for v in (0, 0.25, 0.5, 0.75, 1.0)]
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{chart_id}-t">', f'<title id="{chart_id}-t">{_esc(y_label)}</title>']
    parts += _axes(x_ticks, y_ticks, x0, x1, y0, y1, x_label, y_label)
    for i, text in annotations or []:
        x = sx(i)
        parts.append(f'<line class="annot" x1="{x:.1f}" x2="{x:.1f}" y1="{y0}" y2="{y1}"><title>{_esc(text)}</title></line>')
        parts.append(f'<text class="annot-label" x="{x + 4:.1f}" y="{y0 + 12}">{_esc(text)}</text>')
    sj = []
    for s, vals in series.items():
        slot = slots.get(s, 0)
        segs, cur = [], []
        for i, v in enumerate(vals):
            if v is None:
                if cur:
                    segs.append(cur)
                cur = []
            else:
                cur.append((sx(i), _y(v, y0, y1)))
        if cur:
            segs.append(cur)
        for seg in segs:
            d = " ".join(("M" if j == 0 else "L") + f"{x:.1f},{y:.1f}" for j, (x, y) in enumerate(seg))
            parts.append(f'<path class="line s{slot}" d="{d}"/>')
            for x, y in seg:
                parts.append(marker(slot, x, y))
        sj.append({"id": s, "label": labels.get(s, s), "slot": slot, "values": vals})
    parts.append(f'<line class="crosshair" x1="0" x2="0" y1="{y0}" y2="{y1}" visibility="hidden"/>')
    parts.append(f'<rect class="hit" x="{M["l"]}" y="{y0}" width="{W - M["r"] - M["l"]}" height="{y1 - y0}"/>')
    parts.append("</svg>")
    data = {"type": "category", "xs": [sx(i) for i in range(len(cats))], "cats": cats, "series": sj, "pct": True}
    return (f'<div class="chart" id="{chart_id}" data-chart="{_esc(json.dumps(data))}">' + "".join(parts) +
            legend([(x["label"], x["slot"], "line") for x in sj]) + "</div>")


def bar_rows(chart_id: str, rows: list[dict], legend_items=None) -> str:
    """Horizontal bars, one per row: {label, value in [0,1], slot, text, tip}.

    HTML/CSS rather than SVG, so row labels and values stay at body text size at any
    width. Bars are 16px thick with a 4px rounded data end and a square baseline.
    """
    out = [f'<div class="chart bars" id="{chart_id}"><div class="hbars">']
    for r in rows:
        w = max(0.0, min(1.0, r["value"] or 0.0)) * 100
        out.append(
            f'<div class="hbar-label">{_esc(r["label"])}</div>'
            f'<div class="hbar-track"><div class="bar hbar" style="width:{w:.2f}%;background:var(--series-{r["slot"]})" tabindex="0" '
            f'data-tip="{_esc(r.get("tip", r["text"]))}"></div></div>'
            f'<div class="hbar-value">{_esc(r["text"])}</div>'
        )
    out.append("</div>")
    if legend_items:
        out.append(legend(legend_items))
    out.append("</div>")
    return "".join(out)
