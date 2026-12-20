"""M6: the registry, multi-input cases and every extension point's working example."""

from __future__ import annotations

import tempfile
import types as pytypes
from pathlib import Path

import numpy as np
import pytest

from agneskernel.headers import parse_headers, read_kernel_file
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import contract_problems, discover, get_operator
from agneskernel.sandbox import run_in_sandbox
from agneskernel.types import Case

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = sorted((ROOT / "kernels" / "external").glob("*/*.py"))


# --- registry ---

def test_registry_finds_softmax_with_no_problems():
    ok, problems = discover()
    assert "softmax" in ok and problems == {}


def test_unknown_operator_names_the_available_ones():
    with pytest.raises(FileNotFoundError, match="Available operators: .*softmax"):
        get_operator("no_such_op")


def test_contract_problems_are_plain_sentences():
    spec = get_operator("softmax").spec
    broken = pytypes.ModuleType("agneskernel.operators.softmax")
    broken.SIGNATURE = "def kernel(a)"
    broken.reference = lambda x: x
    problems = contract_problems(spec, broken)
    assert any("must define `make_cases`" in p for p in problems)
    assert any("must define `flops`" in p for p in problems)
    assert any("differs from the signature" in p for p in problems)


def test_spec_reference_must_point_into_its_own_module():
    spec = get_operator("softmax").spec.model_copy(update={"reference": "numpy:exp"})
    assert any("must point into" in p for p in contract_problems(spec, get_operator("softmax").module))


# --- cases ---

def test_cases_are_labelled_and_reproducible():
    spec = get_operator("softmax").spec
    a, b = generate_cases(spec, 5), generate_cases(spec, 5)
    assert a[0].name == "float32/1x7/normal" and a[0].kind == "normal"
    assert a[0].dtype == "float32" and a[0].shape == (1, 7) and len(a[0].args) == 1
    assert all(np.array_equal(x.x, y.x, equal_nan=True) for x, y in zip(a, b, strict=True))


def test_cost_model_for_softmax():
    op = get_operator("softmax").module
    x = np.zeros((4, 8), np.float32)
    assert op.bytes_moved(x) == 2 * 4 * 8 * 4
    assert op.flops(x) == 5 * 32


def test_sandbox_passes_several_arguments_including_scalars():
    code = "import numpy as np\ndef kernel(a, b, n):\n    return (a + b) * n\n"
    a, b = np.ones((2, 3)), np.full((2, 3), 2.0)
    with tempfile.TemporaryDirectory() as tmp:
        run = run_in_sandbox(code, [Case("multi", (a, b, 4))], Path(tmp))
        assert run.ok, run.error
        np.testing.assert_array_equal(run.output(0), np.full((2, 3), 12.0))


# --- metamorphic relations (the example in operators/softmax.py) ---

@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_satisfies_its_own_relations(dtype):
    op = get_operator("softmax")
    tol = op.spec.tolerance_for(dtype)
    rng = np.random.default_rng(3)
    for case in generate_cases(op.spec, 3, [dtype]):
        for rel in op.relations:
            extra = rel.inputs(case.args, rng)
            outs = [op.module.reference(*case.args)] + [op.module.reference(*e) for e in extra]
            got, expected = rel.check(case.args, outs)
            if rel.exact:
                assert np.array_equal(got, expected, equal_nan=True), (rel.name, case.name)
            else:
                assert np.allclose(got, expected, tol.rtol, tol.atol, equal_nan=True), (rel.name, case.name)


# --- red team and external kernels ---

def test_header_parsing_stops_at_code():
    text = "# OPERATOR: softmax\n# BUG: x\n\nimport numpy\n# EXPECT: gate\n"
    assert parse_headers(text) == {"OPERATOR": "softmax", "BUG": "x"}


def test_multi_line_header_values_join_only_when_aligned():
    text = ("# OPERATOR: softmax\n# BUG: first part,\n#      second part\n"
            "# EXPECT: gate\n#   a comment, not a continuation\nimport numpy\n")
    assert parse_headers(text) == {"OPERATOR": "softmax", "BUG": "first part, second part", "EXPECT": "gate"}


# Every planted bug is run in tests/test_redteam.py (M10), once.


@pytest.mark.parametrize("path", EXTERNAL, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_external_kernels_pass_the_same_gate(path):
    code, h = read_kernel_file(path, ("OPERATOR", "SOURCE"))
    spec = get_operator(h["OPERATOR"]).spec
    seed = new_seed()
    ev = evaluate_code(code, spec, generate_cases(spec, seed))
    assert ev.passed, f"seed {seed}: {ev.failure_type}: {ev.error}"


def test_external_example_exists():
    assert EXTERNAL, "kernels/external/ needs at least the worked example"


# --- UI add-ons ---

def test_theme_css_and_partials_reach_every_page():
    from fastapi.testclient import TestClient

    from agneskernel import server

    html = TestClient(server.app).get("/").text
    assert ".site-footnote" in html and "not a formal proof" in html


def test_theme_css_cannot_close_the_style_tag(tmp_path):
    from agneskernel.server import ui_extensions

    (tmp_path / "static").mkdir()
    (tmp_path / "templates" / "partials").mkdir(parents=True)
    (tmp_path / "static" / "theme.css").write_text("a{}</style><script>alert(1)</script>")
    assert "<script>" not in ui_extensions(tmp_path)["theme_css"]
