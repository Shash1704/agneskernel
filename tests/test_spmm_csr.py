"""M7: sparse x dense matrix multiply (CSR), end to end."""

from __future__ import annotations

import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from agneskernel import cli
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.inputs import generate_cases
from agneskernel.operators import spmm_csr as op
from agneskernel.pipeline import evaluate_code, run_pipeline
from agneskernel.prompts import write_messages
from agneskernel.registry import get_operator
from agneskernel.store import Store

ROOT = Path(__file__).resolve().parents[1]
GOOD = (ROOT / "kernels" / "external" / "example" / "spmm_csr.py").read_text()
OFF_BY_ONE = (ROOT / "agneskernel" / "redteam" / "bugs" / "spmm_csr_row_pointer_off_by_one.py").read_text()
SMALL = [[5, 7, 3], [40, 300, 8]]


@pytest.fixture
def spec():
    return get_operator("spmm_csr").spec


@pytest.fixture
def small(spec):
    return spec.model_copy(update={"shapes": SMALL})


def dense(indptr, indices, data, n_rows, n_cols):
    """Independent check: expand CSR into a dense float64 matrix by hand (no scipy)."""
    A = np.zeros((n_rows, n_cols))
    rows = np.repeat(np.arange(n_rows), np.diff(indptr))
    np.add.at(A, (rows, indices), data.astype(np.float64))
    return A


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reference_matches_an_independent_dense_multiply(spec, dtype):
    tol = spec.tolerance_for(dtype)
    for c in generate_cases(spec.model_copy(update={"shapes": [[5, 7, 3], [64, 1023, 16], [300, 2000, 8]]}),
                            21, [dtype]):
        indptr, indices, data, n_rows, n_cols, B = c.args
        if c.kind == "with_nan_inf":  # 0 * inf in a dense multiply makes NaNs that CSR never computes
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            want = (dense(indptr, indices, data, n_rows, n_cols) @ B.astype(np.float64)).astype(dtype)
        out = op.reference(*c.args)
        assert out.shape == (n_rows, B.shape[1]) and out.dtype == np.dtype(dtype), c.name
        assert np.allclose(out, want, tol.rtol, tol.atol, equal_nan=True), c.name


def test_nan_and_inf_propagate_like_csr(small):
    c = next(c for c in generate_cases(small, 3, ["float64"]) if c.kind == "with_nan_inf" and c.shape == (40, 300, 8))
    indptr, indices, data, n_rows, n_cols, B = c.args
    out = op.reference(*c.args)
    p = int(np.flatnonzero(np.isnan(data))[0])
    row = int(np.searchsorted(indptr, p, side="right") - 1)
    assert np.isnan(out[row]).all()                     # a NaN coefficient poisons its whole row
    assert not np.isnan(np.delete(out, row, axis=0)).all()


def test_cases_cover_the_csr_edge_cases(small):
    cases = {c.kind: c.args for c in generate_cases(small, 3, ["float32"]) if c.shape == (40, 300, 8)}
    empty = np.diff(cases["empty_rows"][0])
    assert empty[0] == 0 and empty[-1] == 0
    assert np.diff(cases["dense_row"][0]).max() == 300
    assert cases["single_row"][3] == 1 and cases["single_row"][0].size == 2
    assert cases["empty_matrix"][2].size == 0 and not cases["empty_matrix"][0].any()
    indptr, indices = cases["unsorted_indices"][:2]
    assert any((np.diff(indices[indptr[i]:indptr[i + 1]]) < 0).any() for i in range(40))
    assert not cases["non_contiguous_B"][5].flags.c_contiguous
    data, B = cases["with_nan_inf"][2], cases["with_nan_inf"][5]
    assert np.isnan(data).any() and np.isinf(B).any()
    assert np.isfinite(op.reference(*cases["extreme_values"])).all()  # huge but no overflow
    for args in cases.values():  # well-formed CSR everywhere
        indptr, indices, data, n_rows, n_cols, _ = args
        assert indptr[0] == 0 and indptr[-1] == data.size == indices.size and len(indptr) == n_rows + 1
        assert indices.dtype == np.int64 and (indices < n_cols).all()


def test_cost_model():
    indptr = np.array([0, 2, 2, 3])
    indices = np.array([0, 4, 4])
    data = np.ones(3, np.float32)
    B = np.ones((5, 8), np.float32)
    assert op.flops(indptr, indices, data, 3, 5, B) == 2 * 3 * 8
    # CSR arrays + 2 distinct rows of B + the 3x8 output
    assert op.bytes_moved(indptr, indices, data, 3, 5, B) == 32 + 24 + 12 + 2 * 8 * 4 + 3 * 8 * 4


def test_a_correct_numba_kernel_is_verified(small):
    ev = evaluate_code(GOOD, small, generate_cases(small, 8))
    assert ev.passed, ev.error


def test_a_row_pointer_bug_fails_the_gate(small):
    ev = evaluate_code(OFF_BY_ONE, small, generate_cases(small, 8))
    assert not ev.passed and ev.failure_type == "accuracy"


def test_prompt_explains_csr(spec):
    text = write_messages(spec, ["float32"])[1]["content"]
    assert "indptr[i]:indptr[i+1]" in text and "EMPTY" in text and "(n_rows, n_cols, k)" in text
    assert spec.signature in text


def test_broken_then_repaired_run_offline(small, tmp_path):
    fake = FakeAgnesClient([f"```python\n{OFF_BY_ONE}\n```", f"```python\n{GOOD}\n```"])
    with closing(Store(tmp_path / "runs.db")) as store:
        res = run_pipeline(small, fake, store, seed=5, benchmark=lambda *a: _fast_bench())
        assert res.status == "awaiting_review"
        assert [a.failure_type for a in res.attempts] == ["accuracy", None]
        assert "spmm_csr" in fake.calls[1][1][1]["content"]  # the repair prompt names the operator
        assert json.loads(store.get_run(res.run_id)["dtypes"]) == ["float32", "float64"]


def _fast_bench():
    from agneskernel.bench import BenchCase, BenchResult, Timing

    t = Timing(median_ns=1e6, p10_ns=1e6, p90_ns=1e6)
    fast = Timing(median_ns=4e5, p10_ns=4e5, p90_ns=4e5)
    return BenchResult(ok=True, speedup=2.5, threads=1,
                       cases=[BenchCase(dtype="float32", shape=[40, 300, 8], baseline=t, candidate=fast, speedup=2.5)])


def test_cli_checks_a_local_csr_kernel(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "cli.db"))
    real = cli.load_spec
    monkeypatch.setattr(cli, "load_spec", lambda n: real(n).model_copy(update={"shapes": SMALL}))
    code_file = tmp_path / "k.py"
    code_file.write_text(GOOD)
    code = cli.main(["run", "spmm_csr", "--code-file", str(code_file), "--threads", "1"])
    out = capsys.readouterr().out
    # The kernel must pass the gate and be benchmarked. Whether one thread on these tiny shapes
    # is *significantly* faster than SciPy is timing luck (about 1x), so the exit code may be 1
    # for "slower / CI includes 1", never for an accuracy, safety or runtime failure.
    assert "Verified within tolerance" in out and "Benchmark vs SciPy" in out
    assert code == 0 or "slower failure" in out or "includes 1" in out, out[-1500:]
