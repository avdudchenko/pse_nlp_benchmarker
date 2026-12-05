// PSE NLP Benchmark report: hover layer, variant selector, matrix filters.
// All labels are inserted with textContent (they come from result files).
(function () {
  "use strict";

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function fmtPct(v) { return v === null || v === undefined ? "–" : Math.round(v * 100) + "%"; }

  // value of a step-function profile at tau
  function stepAt(points, tau) {
    var v = 0;
    for (var i = 0; i < points.length; i++) { if (points[i][0] <= tau + 1e-12) v = points[i][1]; else break; }
    return v;
  }

  function attachChart(div) {
    var data;
    try { data = JSON.parse(div.getAttribute("data-chart")); } catch (e) { return; }
    var svg = div.querySelector("svg"), hit = div.querySelector(".hit"), cross = div.querySelector(".crosshair");
    if (!svg || !hit) return;
    var tip = el("div", "tooltip"); tip.hidden = true; div.appendChild(tip);

    function show(evt) {
      var pt = svg.createSVGPoint(); pt.x = evt.clientX; pt.y = evt.clientY;
      var p = pt.matrixTransform(svg.getScreenCTM().inverse());
      var head, rows = [], xPos;
      if (data.type === "profile") {
        var f = Math.min(1, Math.max(0, (p.x - data.x0) / (data.x1 - data.x0)));
        var tau = Math.pow(10, data.logLo + f * (data.logHi - data.logLo));
        xPos = data.x0 + f * (data.x1 - data.x0);
        head = "τ = " + (tau < 10 ? tau.toFixed(2) : tau.toFixed(0)) + "× best";
        data.series.forEach(function (s) { rows.push([s, fmtPct(stepAt(s.points, tau))]); });
      } else {
        var best = 0, d = Infinity;
        data.xs.forEach(function (x, i) { if (Math.abs(x - p.x) < d) { d = Math.abs(x - p.x); best = i; } });
        xPos = data.xs[best];
        head = data.cats[best];
        data.series.forEach(function (s) { rows.push([s, fmtPct(s.values[best])]); });
      }
      cross.setAttribute("x1", xPos); cross.setAttribute("x2", xPos); cross.setAttribute("visibility", "visible");
      tip.replaceChildren(el("div", "head", head));
      rows.forEach(function (r) {
        var row = el("div", "row");
        row.appendChild(el("b", null, r[1]));
        row.appendChild(el("span", "key-line s" + r[0].slot));
        row.appendChild(el("span", "name", r[0].label));
        tip.appendChild(row);
      });
      tip.hidden = false;
      var box = div.getBoundingClientRect();
      var left = evt.clientX - box.left + 14;
      if (left + 220 > box.width) left = evt.clientX - box.left - 230;
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = (evt.clientY - box.top + 10) + "px";
    }
    function hide() { tip.hidden = true; cross.setAttribute("visibility", "hidden"); }
    hit.addEventListener("pointermove", show);
    hit.addEventListener("pointerleave", hide);
  }

  function attachBars(div) {
    var tip = el("div", "tooltip"); tip.hidden = true; div.appendChild(tip);
    div.querySelectorAll(".bar").forEach(function (b) {
      function show(evt) {
        tip.replaceChildren(el("div", null, b.getAttribute("data-tip")));
        tip.hidden = false;
        var box = div.getBoundingClientRect(), r = b.getBoundingClientRect();
        tip.style.left = (r.right - box.left + 8) + "px";
        tip.style.top = (r.top - box.top - 4) + "px";
      }
      b.addEventListener("pointerenter", show);
      b.addEventListener("focus", show);
      b.addEventListener("pointerleave", function () { tip.hidden = true; });
      b.addEventListener("blur", function () { tip.hidden = true; });
    });
  }

  // variant selector: <select data-variant-select> toggles [data-variant] blocks
  function attachVariants() {
    document.querySelectorAll("select[data-variant-select]").forEach(function (sel) {
      function apply() {
        document.querySelectorAll("[data-variant]").forEach(function (blk) {
          blk.hidden = blk.getAttribute("data-variant") !== sel.value;
        });
      }
      sel.addEventListener("change", apply); apply();
    });
  }

  // scope selectors (overview): problems x start
  function attachScopes() {
    // <select data-scope-select="package|start"> show the [data-scope-block] whose data-<name> match every selector
    var sels = document.querySelectorAll("select[data-scope-select]");
    function apply() {
      document.querySelectorAll("[data-scope-block]").forEach(function (blk) {
        var ok = true;
        sels.forEach(function (sel) {
          if (blk.getAttribute("data-" + sel.getAttribute("data-scope-select")) !== sel.value) ok = false;
        });
        blk.hidden = !ok;
      });
    }
    sels.forEach(function (sel) { sel.addEventListener("change", apply); });
    if (!sels.length) {  // no selectors: show the first block only
      document.querySelectorAll("[data-scope-block]").forEach(function (blk, i) { blk.hidden = i > 0; });
    } else { apply(); }
  }

  // OS selector: <select data-os-select> options are the same page in each OS's site
  function attachOsSelect() {
    document.querySelectorAll("select[data-os-select]").forEach(function (sel) {
      sel.addEventListener("change", function () { window.location.href = sel.value; });
    });
  }

  // matrix filters: <select data-filter="problem|track|step|package"> hide rows by data-*
  function attachFilters() {
    var sels = document.querySelectorAll("select[data-filter]");
    if (!sels.length) return;
    function apply() {
      var crit = {};
      sels.forEach(function (s) { if (s.value) crit[s.getAttribute("data-filter")] = s.value; });
      document.querySelectorAll("tr[data-row]").forEach(function (tr) {
        var ok = Object.keys(crit).every(function (k) { return tr.getAttribute("data-" + k) === crit[k]; });
        tr.hidden = !ok;
      });
    }
    sels.forEach(function (s) { s.addEventListener("change", apply); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".chart[data-chart]").forEach(attachChart);
    document.querySelectorAll(".chart.bars").forEach(attachBars);
    attachVariants();
    attachScopes();
    attachOsSelect();
    attachFilters();
  });
})();
