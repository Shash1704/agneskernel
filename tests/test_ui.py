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
