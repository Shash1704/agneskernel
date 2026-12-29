"""Tests for the UI helpers: syntax highlighter and the flow of a run."""

from typing import get_args

from agneskernel.failures import FailureType
from agneskernel.ui import FAIL_STAGE, STOPPED, highlight, pipeline_graph


def test_highlight_escapes_and_keeps_one_row_per_line():
    code = 'def kernel(x):\n    """a\n<b>"""\n    return x  # done\n'
    out = str(highlight(code))
    assert out.count('class="ln"') == 4
    assert "<b>" not in out and "&lt;b&gt;" in out          # model output can never inject HTML
    assert '<span class="tk-keyword">def</span>' in out
    assert '<span class="tk-comment"># done</span>' in out


def a(id, rnd, ft, code="x", gate=None, bench=None):
    return {"id": id, "round": rnd, "model": "m", "failure_type": ft, "code": code, "gate": gate, "bench": bench}


def test_every_failure_has_plain_words():
    assert set(STOPPED) == set(get_args(FailureType)) == set(FAIL_STAGE) | {"syntax"}


def test_flow_has_one_box_per_round_and_the_decision():
    atts = [a(1, 0, "runtime"), {**a(2, 0, "accuracy"), "candidate": 1},
            {**a(3, 1, "slower"), "base_id": 2, "kind": "repair"},
            {**a(4, 2, None, bench={"speedup": 1.69}), "base_id": 3, "kind": "speed"}]
    flow = str(pipeline_graph(atts, "awaiting_review", 4, 4))
    assert flow.count('class="round"') == 3 and flow.count('class="to"') == 3 and flow.count("data-attempt=") == 4
    assert 'class="attempt ok kept selected" data-attempt="4"' in flow
    for words in ("Crashed", "Not accurate", "Not faster", "1.69× faster", "starts from 0B", "starts from 1",
                  "Speed up", "Your turn"):
        assert words in flow, words
    assert "Approved" in str(pipeline_graph(atts, "approved", 4, 4))
    assert 'class="round review' not in str(pipeline_graph(atts[:3], "rejected", 3))


# --- heat map + charts ----------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from agneskernel.ui import accuracy_heatmap, heat_color, token_bars, tolerance_used  # noqa: E402


def TOL(dtype):  # upper-case: it stands in for a tolerance constant
    if dtype == "float32":
        return SimpleNamespace(rtol=1e-5, atol=1e-6)
    return SimpleNamespace(rtol=1e-10, atol=1e-12)


def case(name, passed=True, max_abs=1e-9, ref=0.5, bad=0.0):
    return {"name": name, "passed": passed, "reason": "" if passed else "values differ", "bad_fraction": bad,
            "max_abs": max_abs, "rel_l2": max_abs, "worst_index": [0, 1], "worst_out": ref, "worst_ref": ref}


def test_tolerance_used_is_error_over_allowed_error():
    # allowed error at ref 0.5 = 1e-6 + 1e-5 * 0.5 = 6e-6
    assert abs(tolerance_used(case("x", max_abs=3e-6), 1e-5, 1e-6) - 0.5) < 1e-12
    assert tolerance_used(case("x", max_abs=0.0), 1e-5, 1e-6) == 0.0
    assert tolerance_used(case("x", passed=False), 1e-5, 1e-6) == float("inf")


def test_heat_scale_runs_dark_to_white():
    assert heat_color(0) == "#35150d" and heat_color(1) == "#ff2f4b" != heat_color(0.9)
    assert heat_color(-3) == heat_color(0) and heat_color(7) == heat_color(1)


def test_heatmap_grid_layout_and_worst_case_selected():
    gate = {"cases": [case("float32/1x7/normal"), case("float32/1x7/large_pos", max_abs=5e-6),
                      case("float64/1x7/normal"), case("float64/1x7/large_pos", passed=False, bad=0.25)]}
    h = accuracy_heatmap(gate, TOL)
    assert h["cols"] == [("f32", "1×7"), ("f64", "1×7")]
    assert [k for k, _ in h["rows"]] == ["normal", "large_pos"]
    assert h["selected"] == "float64/1x7/large_pos" and h["failed"] == 1   # a failure beats any pass
    failed = h["cells"]["float64/1x7/large_pos"]
    assert failed["used"] == "failed" and failed["color"] == heat_color(1)
    assert h["cells"]["float32/1x7/large_pos"]["used"] == "83%"           # 5e-6 / 6e-6


def test_small_charts_render():
    atts = [dict(a(1, 0, "runtime"), prompt_tokens=100, completion_tokens=50, reasoning_tokens=0),
            dict(a(2, 1, None), prompt_tokens=200, completion_tokens=300, reasoning_tokens=250)]
    bars = str(token_bars(atts))
    assert bars.count('class="reason"') == 1 and ">R0<" in bars and ">R1<" in bars
