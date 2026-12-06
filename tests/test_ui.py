"""Tests for the UI helpers: syntax highlighter and pipeline graph."""

from agneskernel.ui import highlight, pipeline_graph, stage_states


def test_highlight_escapes_and_keeps_one_row_per_line():
    code = 'def kernel(x):\n    """a\n<b>"""\n    return x  # done\n'
    out = str(highlight(code))
    assert out.count('class="ln"') == 4
    assert "<b>" not in out and "&lt;b&gt;" in out          # model output can never inject HTML
    assert '<span class="tk-keyword">def</span>' in out
    assert '<span class="tk-comment"># done</span>' in out


def a(id, rnd, ft, code="x", gate=None, bench=None):
    return {"id": id, "round": rnd, "model": "m", "failure_type": ft, "code": code, "gate": gate, "bench": bench}


def test_stage_states_map_failures_to_stages():
    states = lambda att: [s for _k, s, _c in stage_states(att)]
    assert states(a(1, 0, "syntax", code=None)) == ["fail", "skip", "skip", "skip", "skip"]
    assert states(a(1, 0, "syntax")) == ["pass", "fail", "skip", "skip", "skip"]  # unparsable code
    assert states(a(1, 0, "compile")) == ["pass", "pass", "fail", "skip", "skip"]
    assert states(a(1, 0, "accuracy")) == ["pass", "pass", "pass", "fail", "skip"]
    assert states(a(1, 0, "slower")) == ["pass", "pass", "pass", "pass", "fail"]
    assert states(a(1, 0, None)) == ["pass"] * 5


def test_graph_draws_repairs_selection_and_review():
    gate = {"cases": [{"passed": True}] * 54}
    atts = [a(1, 0, "runtime"), a(2, 1, "compile"), a(3, 2, None, gate=gate, bench={"speedup": 1.69})]
    svg = str(pipeline_graph(atts, "awaiting_review", 3))
    assert svg.count('class="edge repair"') == 2
    assert 'class="node attempt selected" data-attempt="3"' in svg
    assert "54/54 cases" in svg and "1.69× faster" in svg and "awaiting you" in svg
    assert "Human review" not in str(pipeline_graph(atts[:2], "rejected", 2))


# --- heat map + charts ----------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from agneskernel.ui import (accuracy_heatmap, heat_color, repair_path, sparkbars,  # noqa: E402
                            token_bars, tolerance_used)

TOL = lambda dtype: SimpleNamespace(rtol=1e-5, atol=1e-6) if dtype == "float32" else SimpleNamespace(rtol=1e-10, atol=1e-12)


def case(name, passed=True, max_abs=1e-9, ref=0.5, bad=0.0):
    return {"name": name, "passed": passed, "reason": "" if passed else "values differ", "bad_fraction": bad,
            "max_abs": max_abs, "rel_l2": max_abs, "worst_index": [0, 1], "worst_out": ref, "worst_ref": ref}


def test_tolerance_used_is_error_over_allowed_error():
    # allowed error at ref 0.5 = 1e-6 + 1e-5 * 0.5 = 6e-6
    assert abs(tolerance_used(case("x", max_abs=3e-6), 1e-5, 1e-6) - 0.5) < 1e-12
    assert tolerance_used(case("x", max_abs=0.0), 1e-5, 1e-6) == 0.0
    assert tolerance_used(case("x", passed=False), 1e-5, 1e-6) == float("inf")


def test_heat_scale_runs_dark_to_white():
    assert heat_color(0) == "#12142a" and heat_color(1) == "#fff8e6"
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
    assert str(sparkbars([1, 2, 3], hot={2})).count("<rect") == 3 and 'class="hot"' in str(sparkbars([1, 2], hot={1}))
    assert str(sparkbars([])) == ""
    atts = [dict(a(1, 0, "runtime"), prompt_tokens=100, completion_tokens=50, reasoning_tokens=0),
            dict(a(2, 1, None), prompt_tokens=200, completion_tokens=300, reasoning_tokens=250)]
    path = str(repair_path(atts))
    assert ">runtime<" in path and ">verified<" in path and 'class="bad"' in path and 'class="ok"' in path
    bars = str(token_bars(atts))
    assert bars.count('class="reason"') == 1 and ">R0<" in bars and ">R1<" in bars
