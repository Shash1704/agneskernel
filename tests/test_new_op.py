"""M9: `cli new-op` makes a working operator from two new files, refuses bad input without
leaving files behind, and a broken spec is explained in plain English."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agneskernel import scaffold
from agneskernel.cli import main
from agneskernel.config import SPECS_DIR
from agneskernel.inputs import generate_cases
from agneskernel.pipeline import evaluate_code
from agneskernel.registry import OPERATORS_DIR, discover, get_operator
from agneskernel.spec import SpecError, load_spec

RELU_KERNEL = """
import numpy as np
from numba import njit, prange

@njit(parallel=True, cache=False)
def _k(x, out):
    for i in prange(x.shape[0]):
        for j in range(x.shape[1]):
            v = x[i, j]
            out[i, j] = v if v > 0 or v != v else 0.0
def kernel(x):
    out = np.empty(x.shape, dtype=x.dtype)
    _k(x, out)
    return out
"""


@pytest.fixture
def dirs(tmp_path):
    s, o = tmp_path / "specs", tmp_path / "operators"
    s.mkdir()
    o.mkdir()
    return s, o


def test_new_op_writes_exactly_two_files_that_meet_the_contract(dirs):
    s, o = dirs
    made = scaffold.new_operator("relu", "np.maximum(x, 0)", flops_per_element=1, specs_dir=s, operators_dir=o)
    assert sorted(p.name for p in s.iterdir()) == ["relu.yaml"] and sorted(p.name for p in o.iterdir()) == ["relu.py"]
    spec = load_spec("relu", s)
    assert spec.reference == "agneskernel.operators.relu:reference" and "np.maximum(x, 0)" in spec.notes
    assert made.checked_cases == 2 * 2 * 7   # dtypes x small shapes x case kinds
    code = (o / "relu.py").read_text()
    assert "return np.maximum(x, 0)" in code and "RELATIONS: list[Relation] = []" in code
    assert "agneskernel.operators.relu" not in sys.modules   # checked without polluting imports


@pytest.mark.parametrize("name, expr, message", [
    ("Relu", "x", "lower case"),
    ("class", "x", "lower case"),
    ("relu", "x +", "not a valid Python expression"),
    ("relu", "os.system('ls')", "may only use x, np and math"),
    ("relu", "x.__class__", "private attributes"),
    ("relu", "np.ones(3)", "must use the input `x`"),
    ("relu", "(lambda y: y)(x)", "lambda"),
    ("relu", "x.astype(np.float64)", "turns float32 into float64"),
    ("relu", "x.sum(axis=-1)", "shaped like x"),
    ("relu", "x.sum()", "a single float32 value"),
    ("relu", "np.linalg.solve(x, x)", "fails on the"),
])
def test_bad_input_is_refused_and_leaves_nothing_behind(dirs, name, expr, message):
    s, o = dirs
    with pytest.raises(ValueError, match=message):
        scaffold.new_operator(name, expr, specs_dir=s, operators_dir=o)
    assert not list(s.iterdir()) and not list(o.iterdir())


def test_new_op_never_overwrites_an_operator():
    with pytest.raises(ValueError, match="softmax.yaml already exists"):
        scaffold.new_operator("softmax", "x * 2")
    assert get_operator("softmax")


def test_a_new_operator_runs_end_to_end_from_its_two_files():
    """In the real package folders, as a teammate would: new-op, then the registry, the
    hidden cases and the gate pick it up with no other change. Removed afterwards."""
    name = f"zz_relu_{os.getpid()}"
    try:
        assert main(["new-op", name, "--expr", "np.maximum(x, 0)"]) == 0
        assert name in discover()[0]
        spec = get_operator(name).spec.model_copy(update={"shapes": [[1, 7], [9, 50]]})
        ev = evaluate_code(RELU_KERNEL, spec, generate_cases(spec, 4), seed=4)
        assert ev.passed, ev.gate.reason if ev.gate else ev.error
        wrong = RELU_KERNEL.replace("else 0.0", "else v * 0.01")   # leaky ReLU is not ReLU
        assert not evaluate_code(wrong, spec, generate_cases(spec, 4), seed=4).passed
    finally:
        (SPECS_DIR / f"{name}.yaml").unlink(missing_ok=True)
        (OPERATORS_DIR / f"{name}.py").unlink(missing_ok=True)
        sys.modules.pop(f"agneskernel.operators.{name}", None)
    assert name not in discover()[0]


# --- friendly spec errors -------------------------------------------------------------------

GOOD = (SPECS_DIR / "gelu.yaml").read_text()


def write_spec(tmp_path: Path, text: str, name: str = "gelu") -> Path:
    (tmp_path / f"{name}.yaml").write_text(text)
    return tmp_path


@pytest.mark.parametrize("change, message", [
    (lambda t: t.replace("tolerances:", "tolerance:"), "unknown key `tolerance`; did you mean `tolerances`?"),
    (lambda t: t.replace("dtypes: [float32, float64]", "dtypes: [float16]"), "`dtypes.0` is 'float16'"),
    (lambda t: "\n".join(ln for ln in t.splitlines() if not ln.startswith("signature")),
     "missing key `signature` (the kernel signature"),
    (lambda t: t.replace("[[1, 7],", "[[1, 7, 3],"), "every shape needs 2 numbers (rows, cols)"),
    (lambda t: t.replace("rtol: 1.0e-5", "rtol: small"), "`tolerances.float32.rtol` is 'small'"),
    (lambda t: t.replace("float64: {rtol: 1.0e-10, atol: 1.0e-12}", ""), "no tolerance given for dtypes: ['float64']"),
    (lambda t: t.replace("name: gelu", "name: gelu2"), "`name` is 'gelu2' but the file is called gelu.yaml"),
    (lambda t: t.replace("dtypes: [float32, float64]", "dtypes: [float32, float64"), "is not valid YAML (line"),
    (lambda t: "- just\n- a list\n", "must be a set of `key: value` lines"),
])
def test_a_broken_spec_is_explained_in_plain_english(tmp_path, change, message):
    folder = write_spec(tmp_path, change(GOOD))
    with pytest.raises(SpecError) as e:
        load_spec("gelu", folder)
    assert message in str(e.value) and "specs/gelu.yaml" in str(e.value)
    assert "extra_forbidden" not in str(e.value) and "pydantic" not in str(e.value).lower()


def test_every_problem_is_listed_at_once(tmp_path):
    text = GOOD.replace("tolerances:", "tolerance:").replace("description:", "descr:")
    with pytest.raises(SpecError, match=r"has 4 problem\(s\)"):
        load_spec("gelu", write_spec(tmp_path, text))


def test_discover_reports_a_broken_spec_instead_of_crashing(tmp_path):
    folder = write_spec(tmp_path, GOOD.replace("tolerances:", "tolerance:"))
    ok, problems = discover(folder)
    assert "gelu" not in ok and "did you mean `tolerances`" in problems["gelu"]
