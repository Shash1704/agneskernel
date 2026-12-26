"""Ways past the safety scan and ways to crash the checker, found on 25 Dec 2026. Every one of these worked
before that day: the hidden code ran, or one malformed reply ended the whole run. The kernels do no harm."""

import base64
import subprocess
import sys

import numpy as np
import pytest

from agneskernel.bench import summarize
from agneskernel.inputs import Case, generate_cases
from agneskernel.pipeline import check_bounds, evaluate_code
from agneskernel.registry import get_operator
from agneskernel.safety import scan
from agneskernel.sandbox import GUARDS, describe_exit, run_in_sandbox

pytestmark = pytest.mark.security
HEAD = ("import math\nimport numba\nimport numpy as np\n"
        "from numba import guvectorize, njit, prange, stencil, types, vectorize\n")
KERNEL = "\ndef kernel(x):\n    return np.exp(x)\n"
SECRET = "__import__('os').getcwd()"      # what the attacks try to run


def utf7(text: str) -> str:
    return "+" + base64.b64encode(text.encode("utf-16-be")).decode().rstrip("=") + "-"


@pytest.mark.parametrize("snippet, expect", [
    # Numba runs signature strings through eval().
    (f'@njit("{SECRET}")\ndef f(x):\n    return x', "'njit'"),
    (f'@njit(["{SECRET}"])\ndef f(x):\n    return x', "'njit'"),
    (f'@numba.jit(signature_or_function="{SECRET}")\ndef f(x):\n    return x', "'jit'"),
    (f'@vectorize(["{SECRET}"])\ndef f(x):\n    return x', "'vectorize'"),
    (f'@guvectorize(["{SECRET}"], "(n)->(n)")\ndef f(x, y):\n    y[:] = x', "'guvectorize'"),
    (f's = "{SECRET}"\nf = njit(s)', "'njit'"),
    (f'def f(x):\n    return x\nf = "{SECRET}"\ng = njit(f)', "'njit'"),
    (f'g = lambda f: njit(f)\ng("{SECRET}")\ndef f(x):\n    return x', "'njit'"),
    (f'list(map(njit, ["{SECRET}"]))', "'njit' may only be used"),
    (f'j = numba.njit\nj("{SECRET}")', "'njit' may only be used"),
    # Options passed as a dictionary were not looked at, so fastmath could be switched on.
    ('o = {"fastmath": True}\n@njit(**o)\ndef f(x):\n    return x', "'njit'"),
    ('@njit(parallel=True, fastmath=1)\ndef f(x):\n    return x', "fastmath"),
    # Numba pastes stencil options into source code that it runs.
    ('@stencil(neighborhood=(("0) or print(", 1),))\ndef f(a):\n    return a[0]', "'stencil'"),
    # Calling any C function by name.
    ('f = types.ExternalFunction("getpid", types.int32())', "ExternalFunction"),
    ("from numba.types import ExternalFunction", "ExternalFunction"),
    # Numba's compiler, reached from a compiled function.
    ("@njit\ndef f(x):\n    return x\nf.targetctx.codegen()", "'.targetctx'"),
    # Classes: overloaded operators and text conversion run where the scan cannot see it.
    ("class F(float):\n    pass", "classes"),
    ('F = type("F", (float,), {})', "'type'"),
    ("np.seterr(under='print')", "'.seterr'"),
])
def test_hidden_code_is_refused(snippet, expect):
    r = scan(HEAD + snippet + KERNEL)
    assert not r.ok and r.failure_type == "safety"
    assert any(expect in reason for reason in r.reasons), r.reasons


@pytest.mark.parametrize("codec", ["utf-7", "latin-1", "cp1252"])
def test_a_file_encoding_cannot_hide_code_in_a_comment(codec):
    """The scan read text, but Python reads bytes and obeys a `coding:` line: in UTF-7 this comment
    contains a line break followed by an import."""
    code = f"# coding: {codec}\n{HEAD}# {utf7(chr(10) + 'import os')}{KERNEL}"
    r = scan(code)
    assert not r.ok and "encoding" in r.reasons[0]
    assert scan(f"# -*- coding: utf-8 -*-\n{HEAD}{KERNEL}").ok


@pytest.mark.parametrize("char", ["\u202e", "\u2066", "\u200b", "\u2028", "\x0c", "\x1b"])
def test_characters_a_reviewer_cannot_see_are_refused(char):
    """A person approves what is on the screen; these can make it differ from what runs."""
    r = scan(f"{HEAD}# a comment{char}{KERNEL}")
    assert not r.ok and any("invisible" in reason for reason in r.reasons)


def test_ordinary_numba_options_still_pass():
    r = scan(HEAD + '''
@njit(parallel=True, cache=True, fastmath=False, error_model="numpy", locals={"s": types.float64})
def f(x):
    s = 0.0
    for i in prange(x.size):
        s += x[i]
    return s

def g(x):
    return x + 1

g_fast = njit(g)
h = njit(parallel=True)(g)

@vectorize
def v(x):
    return x

@vectorize([types.float64(types.float64), numba.float32(numba.float32)])
def w(x):
    return x

@guvectorize([(types.float64[:], types.float64[:])], "(n)->(n)")
def u(x, y):
    y[:] = x

@stencil(neighborhood=((-1, 1), (-1, 1)), cval=0.0, standard_indexing=("b",))
def s5(a, b):
    return a[0, 0] + b[0]
''' + KERNEL)
    assert r.ok, r.reasons


# --- a malformed reply is one failed attempt, not the end of the run -----------------------------

@pytest.fixture(scope="module")
def softmax():
    spec = get_operator("softmax").spec
    return spec, [c for c in generate_cases(spec, 1, ["float32"]) if np.prod(c.shape) < 100]


@pytest.mark.parametrize("body, failure", [
    ("return np.array([[None] * x.shape[1]] * x.shape[0], dtype=object)", "runtime"),
    ("return " + "-" * 20_000 + "x", "syntax"),
    ("return " + "+".join(["x"] * 20_000), "syntax"),
    ("return x  # \ud800", "syntax"),
    ("raise ValueError(chr(0xDCFF) * 3)", "runtime"),
    ("print(chr(0xDCFF))\n    return np.zeros_like(x)", "accuracy"),
], ids=["object array", "deep unary", "long sum", "lone surrogate", "undecodable error", "undecodable print"])
def test_malformed_kernels_fail_their_attempt_and_nothing_else(softmax, body, failure):
    spec, cases = softmax
    ev = evaluate_code(f"import numpy as np\n\ndef kernel(x):\n    {body}\n", spec, cases, seed=1)
    assert not ev.passed and ev.failure_type == failure, (ev.failure_type, ev.error[-300:])


# --- checks that do not depend on the scan ---------------------------------------------------------

def sandboxed(code: str, tmp_path, **kw):
    x = np.arange(12, dtype=np.float64).reshape(3, 4)
    head = "import numpy as np\nfrom numba import njit, prange\n"
    return run_in_sandbox(head + code, [Case("tiny", (x,))], tmp_path, **kw)


def test_signature_text_is_refused_even_after_the_scan(tmp_path):
    r = sandboxed("@njit(\"__import__('os').getcwd()\")\ndef kernel(x):\n    return x + 1\n", tmp_path)
    assert r.failure_type == "compile" and "signature given as text is not allowed" in r.error


@pytest.mark.parametrize("body", [
    "out = np.empty_like(x)\n    out[1:] = x[1:]\n    return out",                      # one row never written
    "CALLS.append(1)\n    return x + len(CALLS)",                                       # keeps state
], ids=["unwritten elements", "state between calls"])
def test_the_same_input_must_give_the_same_answer(tmp_path, body):
    r = sandboxed(f"CALLS = []\ndef kernel(x):\n    {body}\n", tmp_path)
    assert r.failure_type == "runtime" and "different answer when called again" in r.error


def test_index_check_names_the_line_and_ignores_other_differences(tmp_path):
    code = ("import numpy as np\nfrom numba import njit\n@njit\ndef go(x, out):\n"
            "    for i in range(x.size{plus}):\n        out[i] = {value}\n"
            "def kernel(x):\n    out = np.empty(x.size)\n    go(x.ravel(), out)\n    return out\n")
    cases = [Case("tiny", (np.ones((2, 3)),), kind="tiny", dtype="float64", shape=(2, 3))]
    assert check_bounds(code.format(plus="", value="x[i]"), cases) == (1, "")
    checked, error = check_bounds(code.format(plus=" + 1", value="x[i]"), cases)
    assert checked == 0 and "out[i] = x[i]" in error and "IndexError" in error
    # Numba and Python differ elsewhere too (0.0 / 0.0): that is not an index problem.
    assert check_bounds(code.format(plus="", value="(x[i] - x[i]) / 0.0"), cases)[1] == ""


def test_a_kernel_that_skips_work_while_timed_gets_no_speedup():
    good = {"dtype": "float32", "shape": [2, 2], "baseline_ns": [100] * 30, "candidate_ns": [50] * 30}
    ok = summarize({"ok": True, "results": [{**good, "wrong_calls": 0}]}, 5, 30, 1)
    bad = summarize({"ok": True, "results": [{**good, "wrong_calls": 3}]}, 5, 30, 1)
    assert not ok.suspicious and bad.suspicious and "wrong results while it was being timed" in bad.suspicious_reason


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS shows a window when a program crashes")
def test_a_crash_on_the_mac_is_quiet_but_still_explained(tmp_path):
    """The process exits by itself instead of dying from the signal, so no crash window opens mid-demo."""
    (tmp_path / "c.py").write_text("import sys\n" + GUARDS + "\nctypes.string_at(8)\n")
    code = subprocess.run([sys.executable, "-I", str(tmp_path / "c.py")], capture_output=True).returncode
    assert code > 0 and "SIGSEGV" in describe_exit(code) and "out-of-bounds" in describe_exit(code)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS shows a window when a program crashes")
@pytest.mark.parametrize("name", ["SIGSEGV", "SIGBUS", "SIGABRT", "SIGILL", "SIGFPE", "SIGTRAP"])
def test_every_kind_of_crash_is_quiet(tmp_path, name):
    """SIGTRAP is what macOS sends when a write outside an array damaged the heap: it was missing at first."""
    (tmp_path / "c.py").write_text(f"import os, sys\n{GUARDS}\nos.kill(os.getpid(), signal.{name})\n")
    code = subprocess.run([sys.executable, "-I", str(tmp_path / "c.py")], capture_output=True).returncode
    assert code > 0 and name in describe_exit(code)
