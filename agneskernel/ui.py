"""Server-side helpers for the web UI: a tiny Python syntax highlighter and the pipeline
node graph (SVG). Both are rendered on the server with no CDN, so the demo works offline.
"""

from __future__ import annotations

import html
import re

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
