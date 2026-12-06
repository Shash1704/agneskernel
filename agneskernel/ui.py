"""Server-side helpers for the web UI: a tiny Python syntax highlighter, the pipeline node
graph, the accuracy heat map and a few small charts (all SVG/HTML). Everything is rendered on
the server with no CDN or chart library, so the demo works offline and as static files.
"""

from __future__ import annotations

import html
import math
import re
from typing import Any, Callable

from markupsafe import Markup

# --- syntax highlighting -------------------------------------------------------------

_TOKEN = re.compile(
    r"(?P<comment>#[^\n]*)"
    r"|(?P<string>[rbfRBF]{0,2}(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|(?P<decorator>@[\w.]+)"
    r"|(?P<number>\b\d+(?:\.\d*)?(?:[eE][+-]?\d+)?\b)"
    r"|(?P<keyword>\b(?:def|return|for|in|if|elif|else|while|import|from|as|with|try|except|raise|and|or|"
    r"not|is|None|True|False|lambda|pass|break|continue|class|yield|global|nonlocal|assert|del|finally)\b)"
    r"|(?P<module>\b(?:np|numpy|numba|math|prange|njit)\b)"
    r"|(?P<call>\b[A-Za-z_]\w*(?=\())"
)


def highlight(code: str) -> Markup:
    """Python source -> HTML lines with line numbers and token colour classes."""
    pieces: list[tuple[str, str]] = []
    pos = 0
    for m in _TOKEN.finditer(code):
        if m.start() > pos:
            pieces.append(("", code[pos:m.start()]))
        pieces.append((m.lastgroup or "", m.group()))
        pos = m.end()
    pieces.append(("", code[pos:]))

    # Split tokens on newlines so multi-line strings still get one row per line.
    lines: list[list[str]] = [[]]
    for cls, text in pieces:
        for i, part in enumerate(text.split("\n")):
            if i:
                lines.append([])
            if part:
                esc = html.escape(part)
                lines[-1].append(f'<span class="tk-{cls}">{esc}</span>' if cls else esc)
    if lines and not lines[-1]:
        lines.pop()
    rows = "".join(f'<div class="ln"><span class="no">{i}</span><span class="src">{"".join(l) or " "}</span></div>'
                   for i, l in enumerate(lines, 1))
    return Markup(f'<div class="code">{rows}</div>')


# --- pipeline graph ------------------------------------------------------------------

STAGES = [("extract", "Extract"), ("safety", "Safety"), ("sandbox", "Sandbox"),
          ("gate", "Accuracy gate"), ("bench", "Benchmark")]
FAIL_STAGE = {"safety": "safety", "compile": "sandbox", "runtime": "sandbox", "timeout": "sandbox",
              "accuracy": "gate", "slower": "bench"}

# Layout (SVG units)
PAD, ROW_H = 24, 112
A_W, A_H = 186, 66          # attempt node
S_W, S_H = 118, 54          # stage node
GAP = 30
S_X0 = PAD + A_W + 44
R_W = 128                   # review node


def stage_states(attempt: dict) -> list[tuple[str, str, str]]:
    """[(stage_key, state, caption)] with state in pass | fail | skip."""
    ft = attempt.get("failure_type")
    if ft == "syntax":  # no code block -> extract failed; code that does not parse -> safety
        fail = "extract" if not attempt.get("code") else "safety"
    else:
        fail = FAIL_STAGE.get(ft) if ft else None
    out, reached_fail = [], False
    for key, _label in STAGES:
        if reached_fail:
            out.append((key, "skip", "not run"))
        elif key == fail:
            out.append((key, "fail", ft))
            reached_fail = True
        else:
            out.append((key, "pass", _pass_caption(key, attempt)))
    return out


def _pass_caption(key: str, a: dict) -> str:
    if key == "gate" and a.get("gate"):
        cases = a["gate"]["cases"]
        return f"{sum(c['passed'] for c in cases)}/{len(cases)} cases"
    if key == "bench" and a.get("bench") and a["bench"].get("speedup"):
        return f"{a['bench']['speedup']:.2f}× faster"
    return "passed"


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def pipeline_graph(attempts: list[dict], run_status: str, selected_id: int | None) -> Markup:
    """One row per attempt: [Round n] -> Extract -> Safety -> Sandbox -> Gate -> Benchmark,
    with a purple 'repair' curve from each failed stage to the next attempt, and a Review
    node after a verified, faster attempt."""
    if not attempts:
        return Markup('<p class="muted">No attempts yet.</p>')
    n = len(attempts)
    width = S_X0 + len(STAGES) * (S_W + GAP) + R_W + PAD
    height = PAD * 2 + n * ROW_H - (ROW_H - A_H)
    # Scales to the canvas width (down to a readable minimum, then scrolls).
    parts = [f'<svg class="graph" viewBox="0 0 {width} {height}" style="max-width:{width}px" '
             f'role="img" aria-label="Pipeline graph">']
    parts.append('<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" '
                 'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrowhead"/></marker></defs>')

    for i, a in enumerate(attempts):
        y = PAD + i * ROW_H
        cy = y + A_H / 2
        states = stage_states(a)
        verified = a.get("failure_type") is None

        # connectors along the row
        x_prev_right = PAD + A_W
        for j, (key, state, _cap) in enumerate(states):
            sx = S_X0 + j * (S_W + GAP)
            cls = "edge dim" if state == "skip" else "edge"
            parts.append(f'<line class="{cls}" x1="{x_prev_right}" y1="{cy}" x2="{sx}" y2="{cy}"/>')
            x_prev_right = sx + S_W

        # attempt node
        sel = " selected" if a["id"] == selected_id else ""
        kind = "write" if a["round"] == 0 else "repair"
        parts.append(
            f'<g class="node attempt{sel}" data-attempt="{a["id"]}" tabindex="0" role="button" '
            f'aria-label="Round {a["round"]}">'
            f'<rect x="{PAD}" y="{y}" width="{A_W}" height="{A_H}" rx="12"/>'
            f'<text class="t1" x="{PAD + 16}" y="{y + 28}">Round {a["round"]} · {kind}</text>'
            f'<text class="t2" x="{PAD + 16}" y="{y + 48}">{_esc(a["model"])}</text></g>')

        # stage nodes
        for j, (key, state, cap) in enumerate(states):
            sx = S_X0 + j * (S_W + GAP)
            sy = cy - S_H / 2
            label = dict(STAGES)[key]
            mark = {"pass": "✓", "fail": "✕", "skip": "–"}[state]
            parts.append(
                f'<g class="node stage {state}"><rect x="{sx}" y="{sy}" width="{S_W}" height="{S_H}" rx="10"/>'
                f'<text class="mark" x="{sx + 14}" y="{sy + 23}">{mark}</text>'
                f'<text class="t1" x="{sx + 30}" y="{sy + 23}">{_esc(label)}</text>'
                f'<text class="t2" x="{sx + 14}" y="{sy + 42}">{_esc(cap)}</text></g>')

        # repair curve: failed stage -> next attempt node
        if not verified and i + 1 < n:
            fail_j = next(j for j, (_k, s, _c) in enumerate(states) if s == "fail")
            fx = S_X0 + fail_j * (S_W + GAP) + S_W / 2
            fy = cy + S_H / 2
            ny = PAD + (i + 1) * ROW_H + A_H / 2
            nx = PAD + A_W
            parts.append(f'<path class="edge repair" marker-end="url(#arr)" '
                         f'd="M{fx},{fy} C{fx},{ny} {nx + 120},{ny} {nx + 2},{ny}"/>')
            lx, ly = (fx + nx) / 2 + 30, (fy + ny) / 2 + 8
            parts.append(f'<g class="chip"><rect x="{lx - 30}" y="{ly - 13}" width="60" height="20" rx="10"/>'
                         f'<text x="{lx}" y="{ly + 1}" text-anchor="middle">repair</text></g>')

        # review node after the verified attempt
        if verified and a.get("bench"):
            rx = S_X0 + len(STAGES) * (S_W + GAP)
            last_right = S_X0 + (len(STAGES) - 1) * (S_W + GAP) + S_W
            parts.append(f'<line class="edge" x1="{last_right}" y1="{cy}" x2="{rx}" y2="{cy}" marker-end="url(#arr)"/>')
            state = {"approved": "pass", "rejected_by_reviewer": "fail"}.get(run_status, "pending")
            cap = {"approved": "approved", "rejected_by_reviewer": "rejected"}.get(run_status, "awaiting you")
            parts.append(f'<g class="node stage review {state}"><rect x="{rx}" y="{cy - S_H / 2}" width="{R_W}" '
                         f'height="{S_H}" rx="10"/><text class="t1" x="{rx + 14}" y="{cy - 4}">Human review</text>'
                         f'<text class="t2" x="{rx + 14}" y="{cy + 15}">{cap}</text></g>')
    parts.append("</svg>")
    return Markup("".join(parts))


# --- accuracy heat map ---------------------------------------------------------------
# Each hidden test case is one cell. Its "heat" is how much of the tolerance budget the
# kernel used at its worst element: |out - ref| / (atol + rtol * |ref|). 1.0 is the
# pass/fail line, so cool cells are far inside tolerance and white-hot cells failed.

HEAT_STOPS = [(0.0, (18, 20, 42)), (0.3, (62, 34, 128)), (0.55, (176, 32, 72)),
              (0.72, (234, 88, 12)), (0.86, (250, 190, 40)), (1.0, (255, 248, 230))]


def heat_color(t: float) -> str:
    """t in [0, 1] -> hex colour on a dark-blue -> red -> orange -> white scale."""
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in zip(HEAT_STOPS, HEAT_STOPS[1:]):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            r, g, b = (round(a + (z - a) * f) for a, z in zip(c0, c1))
            return f"#{r:02x}{g:02x}{b:02x}"
    return "#fff8e6"


def tolerance_used(case: dict, rtol: float, atol: float) -> float:
    """Share of the tolerance used at the worst element (inf for a failed case)."""
    if not case["passed"]:
        return float("inf")
    if not case.get("max_abs"):
        return 0.0
    ref = abs(case["worst_ref"]) if case.get("worst_ref") is not None else 0.0
    return case["max_abs"] / (atol + rtol * ref)


def _heat_t(ratio: float) -> float:
    # Log scale: 1e-7 of the budget -> almost black, 100% -> 0.9, failed -> 1.0 (white).
    if ratio == float("inf"):
        return 1.0
    if ratio <= 0:
        return 0.0
    return min(max(0.9 * (math.log10(ratio) + 7) / 7, 0.02), 0.9)


def _pct(ratio: float) -> str:
    if ratio == float("inf"):
        return "failed"
    if ratio == 0:
        return "0%"
    return "<0.01%" if ratio < 1e-4 else f"{ratio * 100:.2g}%"


def accuracy_heatmap(gate: dict, tolerance: Callable[[str], Any]) -> dict:
    """Gate report -> {cols, rows, cells (by name), selected} for the heat-map grid.
    Columns are dtype x shape, rows are input kinds, in the order the cases were generated."""
    cols: list[tuple[str, str]] = []
    kinds: list[str] = []
    cells: dict[str, dict] = {}
    for c in gate["cases"]:
        dtype, shape, kind = c["name"].split("/")
        if (dtype, shape) not in cols:
            cols.append((dtype, shape))
        if kind not in kinds:
            kinds.append(kind)
        tol = tolerance(dtype)
        ratio = tolerance_used(c, tol.rtol, tol.atol)
        t = _heat_t(ratio)
        cells[c["name"]] = {**c, "kind": kind, "dtype": dtype, "shape": shape.replace("x", "×"),
                            "rtol": tol.rtol, "atol": tol.atol, "used": _pct(ratio), "t": round(t, 3),
                            "color": heat_color(t)}
    worst = max(cells.values(), key=lambda x: (not x["passed"], x["t"]))
    return {
        "cols": [(d.replace("float", "f"), s.replace("x", "×")) for d, s in cols],
        "rows": [(k, [cells.get(f"{d}/{s}/{k}") for d, s in cols]) for k in kinds],
        "cells": cells,
        "selected": worst["name"],
        "failed": sum(not c["passed"] for c in cells.values()),
    }


# --- small server-side charts (SVG, no JS library) -----------------------------------

def sparkbars(values: list[float], width: int = 112, height: int = 30, hot: set[int] | None = None) -> Markup:
    """Thin vertical bars like a sparkline; indices in `hot` are drawn in the alert colour."""
    if not values:
        return Markup("")
    top = max(values) or 1.0
    step = width / len(values)
    bars = []
    for i, v in enumerate(values):
        h = max(2.0, v / top * height)
        cls = ' class="hot"' if hot and i in hot else ""
        bars.append(f'<rect{cls} x="{i * step + step * 0.25:.1f}" y="{height - h:.1f}" '
                    f'width="{max(step * 0.5, 1):.1f}" height="{h:.1f}" rx="0.6"/>')
    return Markup(f'<svg class="spark" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
                  f'aria-hidden="true">{"".join(bars)}</svg>')


def ring(frac: float, cls: str, size: int = 84) -> Markup:
    """A thin circular gauge filled to `frac` (0..1)."""
    r = size / 2 - 4
    circ = 2 * math.pi * r
    on = max(min(frac, 1.0), 0.0) * circ
    c = size / 2
    return Markup(
        f'<svg class="ring {cls}" viewBox="0 0 {size} {size}" width="{size}" height="{size}" aria-hidden="true">'
        f'<circle class="track" cx="{c}" cy="{c}" r="{r:.1f}"/>'
        f'<circle class="fill" cx="{c}" cy="{c}" r="{r:.1f}" stroke-dasharray="{on:.1f} {circ:.1f}" '
        f'transform="rotate(-90 {c} {c})"/></svg>')


def repair_path(attempts: list[dict], width: int = 250, height: int = 104) -> Markup:
    """How far each round got through the 5 stages; repairs show as the line climbing."""
    if not attempts:
        return Markup("")
    top, bottom, left, right = 16, height - 22, 30, width - 30
    n = len(attempts)
    xs = [left + (right - left) * (i / (n - 1) if n > 1 else 0.5) for i in range(n)]
    reached = [sum(s == "pass" for _k, s, _c in stage_states(a)) for a in attempts]
    ys = [bottom - (bottom - top) * r / len(STAGES) for r in reached]
    grid = "".join(f'<line class="grid" x1="{left}" x2="{right}" y1="{bottom - (bottom - top) * k / len(STAGES):.1f}" '
                   f'y2="{bottom - (bottom - top) * k / len(STAGES):.1f}"/>' for k in range(len(STAGES) + 1))
    path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(zip(xs, ys)))
    dots = []
    for a, x, y in zip(attempts, xs, ys):
        ok = a.get("failure_type") is None
        label = "verified" if ok else a["failure_type"]
        dots.append(f'<circle class="{"ok" if ok else "bad"}" cx="{x:.1f}" cy="{y:.1f}" r="4.5"/>'
                    f'<text class="lbl" x="{x:.1f}" y="{y - 9:.1f}" text-anchor="middle">{_esc(label)}</text>'
                    f'<text class="ax" x="{x:.1f}" y="{height - 6}" text-anchor="middle">R{a["round"]}</text>')
    return Markup(f'<svg class="minichart" viewBox="0 0 {width} {height}" role="img" '
                  f'aria-label="Stages reached per round">{grid}<path class="line" d="{path}"/>{"".join(dots)}</svg>')


def bench_ranges(bench: dict, width: int = 250) -> Markup:
    """Median time as a bar (shorter = faster) with a p10-p90 whisker, NumPy vs kernel, per dtype."""
    cases = bench.get("cases") or []
    if not cases:
        return Markup("")
    hi = max(max(c["baseline"]["p90_ns"], c["candidate"]["p90_ns"]) for c in cases) or 1
    left, right, row = 30, width - 52, 16
    x = lambda ns: left + (right - left) * ns / hi
    parts, y = [], 6
    for c in cases:
        parts.append(f'<text class="ax" x="0" y="{y + row - 1}">{_esc(c["dtype"].replace("float", "f"))}</text>')
        for key, cls in (("baseline", "base"), ("candidate", "cand")):
            t = c[key]
            parts.append(f'<rect class="{cls}" x="{left}" y="{y}" width="{max(x(t["median_ns"]) - left, 2):.1f}" height="9" rx="2"/>'
                         f'<line class="whisker" x1="{x(t["p10_ns"]):.1f}" x2="{x(t["p90_ns"]):.1f}" y1="{y + 4.5}" y2="{y + 4.5}"/>'
                         f'<text class="lbl" x="{right + 6}" y="{y + 8}">{t["median_ns"] / 1e6:.2f} ms</text>')
            y += row
        y += 10
    return Markup(f'<svg class="minichart" viewBox="0 0 {width} {y}" role="img" '
                  f'aria-label="Median time per dtype, NumPy vs kernel">{"".join(parts)}</svg>')


def token_bars(attempts: list[dict], width: int = 250, height: int = 104) -> Markup:
    """Stacked bars per round: prompt tokens, visible output, hidden reasoning."""
    if not attempts:
        return Markup("")
    totals = [a["prompt_tokens"] + a["completion_tokens"] for a in attempts]
    top = max(totals) or 1
    base, plot = height - 18, height - 26
    step = width / len(attempts)
    bw = min(26.0, step * 0.45)
    parts = []
    for i, a in enumerate(attempts):
        reasoning = a.get("reasoning_tokens") or 0
        segs = [("prompt", a["prompt_tokens"]), ("out", a["completion_tokens"] - reasoning), ("reason", reasoning)]
        x, y = i * step + (step - bw) / 2, base
        for cls, v in segs:
            h = plot * max(v, 0) / top
            if h > 0:
                y -= h
                parts.append(f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="2"/>')
        parts.append(f'<text class="ax" x="{x + bw / 2:.1f}" y="{height - 4}" text-anchor="middle">R{a["round"]}</text>')
    return Markup(f'<svg class="minichart" viewBox="0 0 {width} {height}" role="img" '
                  f'aria-label="Tokens per round">{"".join(parts)}</svg>')
