"""Server-side helpers for the web UI: a tiny Python syntax highlighter, the pipeline node
graph, the accuracy heat map and a few small charts (all SVG/HTML). Everything is rendered on
the server with no CDN or chart library, so the demo works offline and as static files.
"""

from __future__ import annotations

import html
import itertools
import math
import re
from collections.abc import Callable
from typing import Any

from markupsafe import Markup

from agneskernel.failures import how_far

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
    rows = "".join(f'<div class="ln"><span class="no">{i}</span><span class="src">{"".join(ln) or " "}</span></div>'
                   for i, ln in enumerate(lines, 1))
    return Markup(f'<div class="code">{rows}</div>')


# --- pipeline graph ------------------------------------------------------------------

STAGES = [("extract", "Extract"), ("safety", "Safety"), ("sandbox", "Sandbox"),
          ("gate", "Accuracy gate"), ("bench", "Benchmark")]
FAIL_STAGE = {"safety": "safety", "compile": "sandbox", "runtime": "sandbox", "timeout": "sandbox",
              "accuracy": "gate", "sanity": "bench", "slower": "bench"}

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


def round_label(a: dict, attempts: list[dict]) -> str:
    """"1", or "1B" when the round had several candidates (best-of-N)."""
    many = sum(o["round"] == a["round"] for o in attempts) > 1
    return f"{a['round']}{chr(65 + (a.get('candidate') or 0))}" if many else str(a["round"])


def kind_of(a: dict) -> str:
    """write | repair | speed | edit. Attempts from before M16 have no stored kind."""
    if a["model"] == "human edit":
        return "edit"
    return a.get("kind") or ("write" if a["round"] == 0 else "repair")


def rounds_overview(attempts: list[dict]) -> list[dict]:
    """One entry per round: what it was, its best result, and how many candidates were accepted."""
    out = []
    for rnd in sorted({a["round"] for a in attempts}):
        mine = [a for a in attempts if a["round"] == rnd]
        best = max(mine, key=lambda a: how_far(a["failure_type"], bool(a.get("gate") or a.get("gate_json"))))
        out.append({"round": rnd, "kind": kind_of(mine[0]), "result": best["failure_type"] or "verified",
                    "size": len(mine), "accepted": sum(a["failure_type"] is None for a in mine)})
    return out


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def pipeline_graph(attempts: list[dict], run_status: str, selected_id: int | None,
                   final_id: int | None = None) -> Markup:
    """One row per attempt: [Round n] -> Extract -> Safety -> Sandbox -> Gate -> Benchmark,
    with an orange curve from the failed stage of the candidate a round started from to that
    round, and a Review node after the kernel up for approval (`final_id`; without it, after
    every verified, faster attempt)."""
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
        for j, (_key, state, _cap) in enumerate(states):
            sx = S_X0 + j * (S_W + GAP)
            cls = "edge dim" if state == "skip" else "edge"
            parts.append(f'<line class="{cls}" x1="{x_prev_right}" y1="{cy}" x2="{sx}" y2="{cy}"/>')
            x_prev_right = sx + S_W

        # attempt node
        sel = " selected" if a["id"] == selected_id else ""
        kind, name = kind_of(a), f"Round {round_label(a, attempts)}"
        parts.append(
            f'<g class="node attempt{sel}" data-attempt="{a["id"]}" tabindex="0" role="button" '
            f'aria-label="{name}">'
            f'<rect x="{PAD}" y="{y}" width="{A_W}" height="{A_H}" rx="12"/>'
            f'<text class="t1" x="{PAD + 16}" y="{y + 28}">{name} · {kind}</text>'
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

        # curve: failed stage -> first attempt of the round that repairs this one
        target = next((j for j, o in enumerate(attempts) if o.get("base_id") == a["id"]), None)
        if target is None and i + 1 < n and not attempts[i + 1].get("base_id") and not attempts[i + 1].get("kind"):
            target = i + 1      # recorded before M16: each attempt repaired the one before it
        if not verified and target is not None:
            curve = "speed up" if kind_of(attempts[target]) == "speed" else "repair"
            fail_j = next(j for j, (_k, s, _c) in enumerate(states) if s == "fail")
            fx = S_X0 + fail_j * (S_W + GAP) + S_W / 2
            fy = cy + S_H / 2
            ny = PAD + target * ROW_H + A_H / 2
            nx = PAD + A_W
            parts.append(f'<path class="edge repair" marker-end="url(#arr)" '
                         f'd="M{fx},{fy} C{fx},{ny} {nx + 120},{ny} {nx + 2},{ny}"/>')
            lx, ly = (fx + nx) / 2 + 30, (fy + ny) / 2 + 8
            parts.append(f'<g class="chip"><rect x="{lx - 30}" y="{ly - 13}" width="60" height="20" rx="10"/>'
                         f'<text x="{lx}" y="{ly + 1}" text-anchor="middle">{curve}</text></g>')

        # review node after the verified attempt
        if verified and a.get("bench") and final_id in (None, a["id"]):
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
# pass/fail line, so dark cells are far inside tolerance and red cells failed.

# One hue from dark to pale rust: the paler the cell, the closer to the limit. A failed cell leaves the
# scale altogether (crimson, and the page adds a "!").
HEAT_STOPS = [(0.0, (53, 21, 13)), (0.35, (122, 38, 20)), (0.62, (196, 80, 42)), (0.9, (255, 178, 122))]
HEAT_FAILED = "#ff2f4b"


def heat_color(t: float) -> str:
    """t in [0, 0.9] -> hex colour from dark to pale rust; above that the case failed."""
    t = min(max(t, 0.0), 1.0)
    for (t0, c0), (t1, c1) in itertools.pairwise(HEAT_STOPS):
        if t <= t1:
            f = (t - t0) / (t1 - t0)
            r, g, b = (round(a + (z - a) * f) for a, z in zip(c0, c1, strict=True))
            return f"#{r:02x}{g:02x}{b:02x}"
    return HEAT_FAILED


def tolerance_used(case: dict, rtol: float, atol: float) -> float:
    """Share of the tolerance used at the worst element (inf for a failed case)."""
    if not case["passed"]:
        return float("inf")
    if not case.get("max_abs"):
        return 0.0
    ref = abs(case["worst_ref"]) if case.get("worst_ref") is not None else 0.0
    return case["max_abs"] / (atol + rtol * ref)


def _heat_t(ratio: float) -> float:
    # Log scale: 1e-7 of the budget -> dark, 100% -> 0.9 (pale), failed -> 1.0 (crimson).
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


def ulp_text(c: dict) -> str:
    """'1.4 vs 0.9 ULP' for oracle-checked cases, 'tolerance only' otherwise."""
    if c.get("max_ulp_cand") is None:
        return "tolerance only"
    return f"{c['max_ulp_cand']:.3g} vs {c['max_ulp_base']:.3g} ULP"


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
        # M12: the gate stores the share of the allowed error used (ULP ratio / k, or the
        # tolerance share for tolerance-only cases). Older runs fall back to recomputing it.
        ratio = c["used"] if c.get("used") is not None and c["passed"] else tolerance_used(c, tol.rtol, tol.atol)
        t = _heat_t(ratio)
        cells[c["name"]] = {**c, "ulp_text": ulp_text(c), "kind": kind, "dtype": dtype,
                            "shape": shape.replace("x", "×"),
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
            w = max(x(t["median_ns"]) - left, 2)
            x10, x90 = x(t["p10_ns"]), x(t["p90_ns"])
            parts.append(f'<rect class="{cls}" x="{left}" y="{y}" width="{w:.1f}" height="9" rx="2"/>'
                         f'<line class="whisker" x1="{x10:.1f}" x2="{x90:.1f}" y1="{y + 4.5}" y2="{y + 4.5}"/>'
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
        cx = x + bw / 2
        parts.append(f'<text class="ax" x="{cx:.1f}" y="{height - 4}" text-anchor="middle">'
                     f'R{round_label(a, attempts)}</text>')
    return Markup(f'<svg class="minichart" viewBox="0 0 {width} {height}" role="img" '
                  f'aria-label="Tokens per round">{"".join(parts)}</svg>')


def rate_bars(groups: list[dict], width: int = 560) -> Markup:
    """Pass rates as horizontal bars with a 95% interval whisker and the counts.
    groups: [{"label", "bars": [{"label", "k", "n", "ci": (lo, hi) | None}]}]"""
    left, right, y, parts = 200, width - 90, 4, []
    span = right - left
    for g in groups:
        parts.append(f'<text class="lbl" x="0" y="{y + 12}">{_esc(g["label"])}</text>')
        for i, b in enumerate(g["bars"]):
            rate = b["k"] / b["n"] if b["n"] else 0
            parts.append(f'<text class="ax" x="{left - 8}" y="{y + 11}" text-anchor="end">{_esc(b["label"])}</text>'
                         f'<rect class="{"cand" if i else "base"}" x="{left}" y="{y + 2}" '
                         f'width="{max(span * rate, 1):.1f}" height="11" rx="2"/>')
            if b["ci"]:
                lo, hi = (left + span * v for v in b["ci"])
                parts.append(f'<line class="whisker" x1="{lo:.1f}" x2="{hi:.1f}" y1="{y + 7.5}" y2="{y + 7.5}"/>')
            parts.append(f'<text class="lbl" x="{right + 8}" y="{y + 11}">'
                         f'{f"{rate:.0%}" if b["n"] else "-"} ({b["k"]}/{b["n"]})</text>')
            y += 19
        y += 12
    return Markup(f'<svg class="minichart" viewBox="0 0 {width} {y}" role="img" '
                  f'aria-label="Pass rates with 95% intervals">{"".join(parts)}</svg>')
