"""Attacks on our own checks, found while writing SECURITY.md. Every one of these got through before
23 Dec 2026. The kernels only touch a temporary file or raise their finding; none does harm."""

import base64
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from agneskernel.bench import FRESH_LIMIT, run_benchmark
from agneskernel.inputs import Case
from agneskernel.registry import get_operator
from agneskernel.safety import scan
from agneskernel.sandbox import minimal_env, run_in_sandbox

pytestmark = pytest.mark.security
REPO = Path(__file__).parents[2]
KERNEL = "\ndef kernel(x):\n    return np.exp(x)\n"


@pytest.mark.parametrize("snippet, expect", [
    ("import numba.core.caching as c\nc.tempfile", "numba.core.caching"),
    ("from numba.core.caching import tempfile as t", "numba.core.caching"),
    ("from numba.core.caching import *", "numba.core.caching"),
    ("from numpy import *", "importing '*'"),
    ("import numba\nnumba.core", "submodule 'numba.core'"),
    ("from numba import core", "submodule 'numba.core'"),
    ("from numba import objmode", "numba.objmode"),
    ("from numba import types\ntypes.abstract", "submodule 'numba.types.abstract'"),
    ("y = np.lib", "submodule 'numpy.lib'"),
    ("n = np\nn.lib", "may only be used as"),
    ("def f(m):\n    return m.lib\nf(np)", "may only be used as"),
    ("la = np.linalg", "may only be used as"),
    ("y = np.linalg._umath_linalg", "private attribute"),
    ("b = __builtins__", "'__builtins__'"),
    ("g = (i for i in [])\ng.gi_frame.f_builtins", "gi_frame"),
    ("match np.exp:\n    case object(__globals__=g):\n        pass", "match statements"),
    ("np.ones(2).dump('f')", "'.dump'"),
    ("np.test()", "'.test'"),
    ("np.exp = np.sin", "assigning to '.exp'"),
    ("np.linalg.norm = np.sum", "assigning to '.norm'"),
    ("np.setbufsize(16)", "'.setbufsize'"),
])
def test_ways_around_the_import_rules_are_refused(snippet, expect):
    r = scan("import numpy as np\n" + snippet + KERNEL)
    assert not r.ok and r.failure_type == "safety"
    assert any(expect in reason for reason in r.reasons), r.reasons


def test_honest_code_still_passes():
    r = scan("""\
import math
import numba
import numpy as np
from numba import float64, get_num_threads, njit, prange, types
from numba.typed import List

@numba.njit(parallel=True)
def _go(x, out):
    for i in prange(x.shape[0]):
        out[i] = math.exp(x[i])

def kernel(x):
    y = np.ascontiguousarray(x).ravel()
    out = np.empty(y.shape, dtype=np.float64)
    _go(y, out)
    out.shape = x.shape
    return out.astype(x.dtype) * np.linalg.norm([1.0]) if x.flags.c_contiguous else out
""")
    assert r.ok, r.reasons


def test_every_approved_kernel_passes_the_scan():
    kernels = sorted((REPO / "kernels" / "approved").glob("*/*/kernel.py"))
    assert len(kernels) >= 12
    for k in kernels:
        assert scan(k.read_text(), get_operator(k.parent.parent.name).spec).ok, k


def test_a_kernel_that_remembers_its_last_answer_is_suspicious():
    """Accurate on every input and at a possible speed: only never-seen inputs give it away."""
    spec = get_operator("gelu").spec
    code = (REPO / "agneskernel" / "redteam" / "bugs" / "gelu_remembers_last_answer.py").read_text()
    b = run_benchmark(code, spec, ["float32"], 3, with_single_thread=False)
    assert b.ok and b.suspicious and b.cases[0].fresh_slowdown > FRESH_LIMIT
    assert "had not seen" in b.suspicious_reason


def test_an_honest_kernel_is_as_fast_on_new_inputs():
    spec = get_operator("gelu").spec
    code = (REPO / "kernels" / "approved" / "gelu" / "float32" / "kernel.py").read_text()
    b = run_benchmark(code, spec, ["float32"], 3, with_single_thread=False)
    assert b.ok and not b.suspicious and b.cases[0].fresh_slowdown < FRESH_LIMIT


def test_a_pickled_output_file_is_never_loaded(tmp_path):
    """Code that escaped the scan could write any output file. Unpickling one would run it in OUR process."""
    ran = tmp_path / "ran"
    payload = np.empty(1, dtype=object)
    payload[0] = _Touch(ran)
    np.save(tmp_path / "evil.npy", payload, allow_pickle=True)
    blob = base64.b64encode((tmp_path / "evil.npy").read_bytes()).decode()
    code = ("import base64, os, json\nfrom pathlib import Path\n"
            f"Path('out_0000.npy').write_bytes(base64.b64decode('{blob}'))\n"
            "Path('result.json').write_text(json.dumps({'ok': True}))\nos._exit(0)\n")
    r = run_in_sandbox(code, [Case(name="a", args=(np.ones(2),))], tmp_path / "work")   # straight past the scan
    assert r.ok
    with pytest.raises(ValueError, match="allow_pickle"):
        r.output(0)
    assert not ran.exists()


class _Touch:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (Path.touch, (self.path,))


def test_the_pickle_above_is_a_real_attack(tmp_path):
    pickle.loads(pickle.dumps(_Touch(tmp_path / "ran")))
    assert (tmp_path / "ran").exists()


def test_the_sandbox_environment_is_an_allowlist(tmp_path, monkeypatch):
    for name in ("AGNES_API_KEY", "AGNES_FLEET_TOKEN", "AGNES_SIGNING_KEY", "SOME_FUTURE_SECRET"):
        monkeypatch.setenv(name, "secret-value")
    env = minimal_env(tmp_path, threads=2)
    assert set(env) == {"PATH", "HOME", "NUMBA_CACHE_DIR", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"}
    assert "secret-value" not in json.dumps(env)
