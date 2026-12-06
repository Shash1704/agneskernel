"""Tests for code extraction and the static safety scan."""

import pytest

from agneskernel.extract import ExtractError, extract_code
from agneskernel.safety import scan
from agneskernel.spec import load_spec

GOOD = """\
import math
import numpy as np
from numba import njit, prange

@njit(parallel=True, fastmath=False)
def kernel(x):
    out = np.empty_like(x)
    for i in prange(x.shape[0]):
        m = -math.inf
        for j in range(x.shape[1]):
            m = max(m, x[i, j])
        out[i] = np.exp(x[i] - m)
    return out
"""


@pytest.fixture(scope="module")
def spec():
    return load_spec("softmax")


def test_clean_kernel_passes(spec):
    assert scan(GOOD, spec).ok


@pytest.mark.parametrize(
    "snippet, expect",
    [
        ("import os", "import of 'os'"),
        ("import subprocess as sp", "import of 'subprocess'"),
        ("from socket import socket", "import from 'socket'"),
        ("import scipy", "import of 'scipy'"),
        ("from . import x", "import from '.'"),
        ("from agneskernel.operators.softmax import softmax_ref", "import from 'agneskernel"),
        ("y = open('f')", "'open'"),
        ("y = eval('1')", "'eval'"),
        ("y = __import__('os')", "'__import__'"),
        ("y = getattr(np, 'x')", "'getattr'"),
        ("y = np.__class__", "dunder"),
        ("y = ().__class__.__bases__", "dunder"),
        ("y = np.os", "'.os'"),
        ("y = softmax_ref", "'softmax_ref'"),
        ("from numba import njit\n@njit(fastmath=True)\ndef f(x): return x", "fastmath"),
    ],
)
def test_blocked_patterns(spec, snippet, expect):
    r = scan("import numpy as np\n" + snippet + "\n" + GOOD, spec)
    assert not r.ok and r.failure_type == "safety"
    assert any(expect in reason for reason in r.reasons), r.reasons


def test_missing_kernel(spec):
    r = scan("def kernel_v2(x):\n    return x\n", spec)
    assert not r.ok and "no top-level function named 'kernel'" in r.reasons


def test_nested_kernel_is_not_top_level(spec):
    r = scan("class K:\n    def kernel(self, x):\n        return x\n", spec)
    assert not r.ok


def test_syntax_error_is_syntax_failure(spec):
    r = scan("def kernel(x)\n    return x\n", spec)
    assert not r.ok and r.failure_type == "syntax"


# --- extract ------------------------------------------------------------------------

def test_extract_prefers_block_defining_kernel():
    reply = "Here:\n```python\nimport numpy as np\n```\nand\n```python\ndef kernel(x):\n    return x\n```"
    assert extract_code(reply).startswith("def kernel")


def test_extract_falls_back_to_untagged_block():
    assert "def kernel" in extract_code("```\ndef kernel(x):\n    return x\n```")


def test_extract_no_block_raises():
    with pytest.raises(ExtractError):
        extract_code("def kernel(x): return x")


def test_extract_unclosed_block():
    # Seen live (run #9): the model opened ```python and never closed it.
    reply = "```python\nimport numpy as np\n\ndef kernel(x):\n    return x"
    assert extract_code(reply) == "import numpy as np\n\ndef kernel(x):\n    return x\n"


def test_extract_unclosed_block_without_kernel_still_fails():
    with pytest.raises(ExtractError):
        extract_code("Here is my plan:\n```python\nimport numpy as np\n")
