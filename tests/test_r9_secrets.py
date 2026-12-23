"""R9: API keys stay server-side and never reach the browser (or the models, or the database).

Each test closes one path a key could travel: API error text, a kernel reading the key file,
a kernel's stderr, stored rows, and the HTML/JSON the browser receives."""

import json

import pytest

from agneskernel import server
from agneskernel.agnes_client import explain_api_error
from agneskernel.config import get_settings
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.redact import MASK, redact
from agneskernel.safety import scan
from agneskernel.store import AttemptRecord, Store
from tests.test_pipeline_offline import reply, run, spec, store  # noqa: F401 (fixtures)
from tests.test_sandbox import GOOD_NUMBA
from tests.test_server import SECRET, isolated, page, start_and_finish, use_fake  # noqa: F401 (autouse)

# --- redaction --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    f"boom {SECRET} boom",                                     # the exact key
    f"Incorrect API key provided: {SECRET[:30]}",              # a truncated echo of it
    "Incorrect API key provided: sk-ab************cdef",       # a masked echo (any key)
    "Authorization: Bearer abcdef123456",                      # a header
    'config: {"api_key": "zz-secret-value-123"}',               # a key=value dump
])
def test_redact_removes_keys(text):
    out = redact(text, SECRET)
    assert MASK in out and SECRET[:16] not in out
    assert "abcdef123456" not in out and "zz-secret-value-123" not in out and "****cdef" not in out


def test_redact_leaves_ordinary_text_alone():
    for text in ("AGNES_API_KEY is not set. Copy .env.example to .env and add your key.",
                 "mask-rcnn task-specific", "max_abs=1.2e-07, rel_l2=3.4e-08", ""):
        assert redact(text, SECRET) == text


def test_api_error_text_is_redacted():
    class BadRequest(Exception):
        status_code = 400
    msg = explain_api_error(BadRequest(f"Invalid key {SECRET}"), get_settings())
    assert SECRET not in msg and MASK in msg and "HTTP 400" in msg


# --- a kernel must not be able to read the key file -------------------------------------

@pytest.mark.parametrize("line", [
    'np.loadtxt("../.env", dtype=str)', 'np.genfromtxt(".env", dtype=str)', 'np.fromfile(".env", dtype=np.uint8)',
    'np.load(".env")', 'np.memmap(".env")', 'x.tofile("out")', 'np.lib.npyio.loadtxt(".env")',
    'np.ctypeslib.load_library("libc", ".")',
])
def test_safety_blocks_numpy_file_access(line):
    code = f"import numpy as np\n\ndef kernel(x):\n    y = {line}\n    return x\n"
    res = scan(code)
    assert not res.ok and res.failure_type == "safety", line


@pytest.mark.parametrize(
    "imp", ["from numpy import loadtxt", "import numpy.lib.npyio", "from numpy.lib.npyio import loadtxt"])
def test_safety_blocks_file_access_imports(imp):
    assert not scan(f"import numpy as np\n{imp}\n\ndef kernel(x):\n    return x\n").ok


def test_correct_kernel_still_passes_safety():
    assert scan(GOOD_NUMBA).ok


# --- whatever a kernel prints never reaches the model, the database or the browser ------

def test_kernel_stderr_with_the_key_is_redacted_everywhere(spec, store, monkeypatch):  # noqa: F811
    # Simulates a leak the other layers missed: the kernel's error message contains the key.
    # The key appears only at run time (built from two halves), as it would if it had been read.
    half = len(SECRET) // 2
    leaky = (f"import numpy as np\n\ndef kernel(x):\n"
             f"    raise ValueError('token ' + '{SECRET[:half]}' + '{SECRET[half:]}')\n")
    client = FakeAgnesClient([reply(leaky), reply(GOOD_NUMBA)])
    res = run(spec, client, store, ["float32"])
    assert res.status == "awaiting_review"
    first = store.attempts(res.run_id)[0]
    assert first["failure_type"] == "runtime" and SECRET not in first["error"] and MASK in first["error"]
    assert SECRET not in store.attempts(res.run_id)[1]["prompt"]          # the repair model never saw it


def test_store_never_writes_the_key(tmp_path):
    s = Store(tmp_path / "r9.db")
    rid = s.create_run("softmax", 1, ["float32"])
    s.add_attempt(rid, AttemptRecord(round=0, model="m", prompt="[]", response=f"x {SECRET}", code=None,
                                     failure_type="syntax", error=f"y {SECRET}"))
    s.finish_run(rid, "error", error=f"z {SECRET}")
    dump = "\n".join(s.conn.iterdump())
    s.close()
    assert SECRET not in dump


def test_browser_never_receives_the_key_even_from_old_rows(monkeypatch):
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    with server.closing(server.open_store()) as st:   # an old row written before redaction existed
        st.conn.execute("UPDATE attempts SET error = ? WHERE run_id = ?", (f"old {SECRET}", run_id))
        st.conn.commit()
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    index = server.dashboard(page("/dashboard")).body.decode()
    assert SECRET not in html and SECRET not in index
    assert SECRET not in json.dumps(server.list_runs()) and SECRET not in json.dumps(server.get_run(run_id))
