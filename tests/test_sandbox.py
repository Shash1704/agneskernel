"""Tests for the subprocess sandbox and the safety -> sandbox -> gate evaluation.

These run real subprocesses and real Numba compiles, on small shapes to stay fast.
"""

import pytest

from agneskernel import pipeline
from agneskernel.inputs import generate_cases
from agneskernel.pipeline import evaluate_code
from agneskernel.sandbox import run_in_sandbox
from agneskernel.spec import load_spec

GOOD_NUMBA = """\
import math
import numpy as np
from numba import njit, prange

@njit(parallel=True)
def kernel(x):
    n, d = x.shape
    out = np.empty((n, d), dtype=x.dtype)
    for i in prange(n):
        m = x[i, 0]
        for j in range(1, d):
            if x[i, j] > m:
                m = x[i, j]
        row = np.empty(d, dtype=np.float64)  # stay in float64 until the final divide
        s = 0.0
        c = 0.0                              # Kahan compensation: as accurate as NumPy's pairwise sum
        for j in range(d):
            row[j] = math.exp(x[i, j] - m)
            y = row[j] - c
            t = s + y
            c = (t - s) - y
            s = t
        for j in range(d):
            out[i, j] = row[j] / s
    return out
"""

UNSTABLE_NUMBA = """\
import numpy as np
from numba import njit

@njit
def kernel(x):
    e = np.exp(x)
    out = np.empty_like(e)
    for i in range(x.shape[0]):
        out[i] = e[i] / e[i].sum()
    return out
"""


@pytest.fixture(scope="module")
def spec():
    return load_spec("softmax").model_copy(update={"shapes": [[1, 7], [16, 33]]})


@pytest.fixture(scope="module")
def cases(spec):
    return generate_cases(spec, seed=99)


def test_good_numba_kernel_verified_within_tolerance(spec, cases):
    r = evaluate_code(GOOD_NUMBA, spec, cases)
    assert r.passed, r.error
    assert r.failure_type is None and len(r.gate.cases) == len(cases)


def test_unstable_kernel_fails_accuracy(spec, cases):
    r = evaluate_code(UNSTABLE_NUMBA, spec, cases)
    assert not r.passed and r.failure_type == "accuracy"
    assert "large_pos" in r.error or "large_neg" in r.error


def test_blocked_import_never_reaches_sandbox(spec, cases, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("sandbox must not run for unsafe code")
    monkeypatch.setattr(pipeline, "run_in_sandbox", boom)
    r = evaluate_code("import os\n" + GOOD_NUMBA, spec, cases)
    assert r.failure_type == "safety" and "import of 'os'" in r.error


def test_timeout(spec, cases, tmp_path):
    code = "def kernel(x):\n    while True:\n        pass\n"
    r = run_in_sandbox(code, cases[:1], tmp_path, timeout_s=3)
    assert not r.ok and r.failure_type == "timeout"


def test_numba_typing_error_is_compile_failure(spec, cases, tmp_path):
    code = "from numba import njit\n@njit\ndef kernel(x):\n    return x + 'a'\n"
    r = run_in_sandbox(code, cases[:1], tmp_path)
    assert r.failure_type == "compile" and r.case == cases[0].name


def test_module_level_error_is_compile_failure(spec, cases, tmp_path):
    r = run_in_sandbox("import numpy as np\nnp.does_not_exist\ndef kernel(x):\n    return x\n", cases[:1], tmp_path)
    assert r.failure_type == "compile" and "does_not_exist" in r.error


def test_runtime_error_reports_case(spec, cases, tmp_path):
    r = run_in_sandbox("def kernel(x):\n    raise ValueError('bad row')\n", cases[:1], tmp_path)
    assert r.failure_type == "runtime" and "bad row" in r.error and r.case == cases[0].name


def test_non_array_return_is_runtime_failure(spec, cases, tmp_path):
    r = run_in_sandbox("def kernel(x):\n    return 1.0\n", cases[:1], tmp_path)
    assert r.failure_type == "runtime" and "ndarray" in r.error


def test_sandbox_env_has_no_api_key(spec, cases, tmp_path, monkeypatch):
    # Bypasses the safety scan on purpose to inspect the child's environment directly.
    monkeypatch.setenv("AGNES_API_KEY", "sk-test-should-not-leak")
    code = (
        "import os\nimport numpy as np\n"
        "def kernel(x):\n    return np.array([1.0 if 'AGNES_API_KEY' in os.environ else 0.0])\n"
    )
    r = run_in_sandbox(code, cases[:1], tmp_path)
    assert r.ok and r.output(0)[0] == 0.0


def test_non_contiguous_input_survives_roundtrip(spec, cases, tmp_path):
    nc = [c for c in cases if c.kind == "non_contiguous" and min(c.shape) > 1][:1]
    code = "import numpy as np\ndef kernel(x):\n    return np.array([float(x.flags.c_contiguous)])\n"
    r = run_in_sandbox(code, nc, tmp_path)
    assert r.ok and r.output(0)[0] == 0.0


# --- crashes: no Python traceback, so the exit signal must be explained ----------------

@pytest.mark.parametrize("sig, hint", [("SIGSEGV", "out-of-bounds"), ("SIGBUS", "out-of-bounds"),
                                       ("SIGKILL", "memory limit")])
def test_crash_signal_is_explained(cases, tmp_path, sig, hint):
    # Bypasses the safety scan on purpose: kill the child with a specific signal.
    code = f"import os, signal\ndef kernel(x):\n    os.kill(os.getpid(), signal.{sig})\n"
    r = run_in_sandbox(code, cases[:1], tmp_path)
    assert r.failure_type == "runtime"
    assert f"crashed with {sig}" in r.error and hint in r.error


def test_real_numba_out_of_bounds_write_is_explained(spec, cases, tmp_path):
    # The run #7 situation: Numba skips bounds checks, so a wild write kills the process.
    code = (
        "import numpy as np\nfrom numba import njit\n"
        "@njit\ndef kernel(x):\n    out = np.empty_like(x)\n"
        "    for k in range(0, 10**12, 10**6):\n        out.flat[k] = 1.0\n    return out\n"
    )
    r = run_in_sandbox(code, cases[:1], tmp_path)
    assert r.failure_type == "runtime" and "crashed with SIG" in r.error and "out-of-bounds" in r.error


def test_describe_exit_plain_codes():
    from agneskernel.sandbox import describe_exit
    assert "exited with code 3" in describe_exit(3)
    assert "unknown signal" in describe_exit(-999)


def test_a_read_only_result_is_refused_with_a_reason(spec):
    code = "import numpy as np\n\ndef kernel(x):\n    return np.broadcast_to(x.dtype.type(0.5), x.shape)\n"
    ev = evaluate_code(code, spec, generate_cases(spec, 1, ["float32"]), seed=1)
    assert not ev.passed and "read-only" in ev.error
