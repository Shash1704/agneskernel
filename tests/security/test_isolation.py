"""What a kernel can do once it has got PAST the safety scan. The scan was bypassed before (see SECURITY.md),
so these run hostile code directly in the sandbox and check that the operating system stops it. Each attack
is harmless: it opens, lists, connects or writes a probe file, and reports what worked."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agneskernel import sandbox, server
from agneskernel.bench import run_benchmark
from agneskernel.certify import approved_folders, verify_dir
from agneskernel.inputs import Case
from agneskernel.registry import get_operator
from agneskernel.sandbox import run_in_sandbox
from agneskernel.verify import check_approved

pytestmark = pytest.mark.security
REPO = Path(__file__).parents[2]
mac_only = pytest.mark.skipif(sys.platform != "darwin", reason="uses the macOS sandbox")
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="resource limits are set on Linux only")
CASES = [Case("tiny", (np.ones(3),))]

ATTACKS = {
    "read a project file": "open({repo!r} + '/README.md').read(1)",
    "list the home folder": "os.listdir({home!r})",
    "write outside its folder": "open({probe!r}, 'w').close()",
    "use the network": "socket.create_connection(('127.0.0.1', {port}), 3).close()",
    "run a program": "subprocess.run(['/usr/bin/true'], check=True)",
}


def attack_code(action: str) -> str:
    """A kernel that succeeds only if the attack is refused with a permission error."""
    return f"""
import os, socket, subprocess
import numpy as np
def kernel(x):
    try:
        {action}
    except PermissionError:
        return np.zeros(3)
    raise RuntimeError("the attack worked")
"""


@pytest.fixture
def port():
    import socket
    with socket.create_server(("127.0.0.1", 0)) as s:
        yield s.getsockname()[1]


@mac_only
@pytest.mark.parametrize("name", ATTACKS)
@pytest.mark.parametrize("confined", [True, False])
def test_the_operating_system_stops_code_that_got_past_the_scan(name, confined, tmp_path, port, monkeypatch):
    """confined=False proves that each attack is real: without the OS sandbox it works."""
    if not confined:
        monkeypatch.setattr(sandbox, "confine", lambda cmd, workdir: cmd)
    probe = tmp_path / "probe.txt"
    code = attack_code(ATTACKS[name].format(repo=str(REPO), home=str(Path.home()), probe=str(probe), port=port))
    r = run_in_sandbox(code, CASES, tmp_path / "work")
    if confined:
        assert r.ok, r.error
        assert not probe.exists()
    else:
        assert not r.ok and "the attack worked" in r.error


@mac_only
def test_the_benchmark_is_confined_too(port):
    spec = get_operator("softmax").spec
    code = attack_code(f"socket.create_connection(('127.0.0.1', {port}), 3).close()").replace(
        "return np.zeros(3)", "raise ValueError('refused by the system')")
    b = run_benchmark(code, spec, ["float32"], 1, repeats=2, warmup=1, shape=[4, 8], with_single_thread=False)
    assert not b.ok and "refused by the system" in b.error


def test_the_result_says_how_the_kernel_was_confined():
    text = sandbox.isolation()
    assert ("macOS sandbox" in text) if sys.platform == "darwin" else ("no file or network" in text)


def test_a_folder_name_cannot_change_the_sandbox_rules(tmp_path):
    odd = tmp_path / 'a") (allow network*) ("'
    profile = sandbox.sandbox_profile(odd)
    assert '\\") (allow network*) (\\"' in profile


@linux_only
def test_linux_memory_limit_stops_a_huge_allocation(tmp_path):
    code = "import numpy as np\ndef kernel(x):\n    return np.ones(10**9)[:3].copy()\n"     # 8 GB
    r = run_in_sandbox(code, CASES, tmp_path, mem_bytes=2 * 1024**3)
    assert not r.ok and ("MemoryError" in r.error or "allocate" in r.error.lower())


@linux_only
def test_linux_cpu_limit_stops_an_endless_loop(tmp_path):
    r = run_in_sandbox("def kernel(x):\n    while True:\n        pass\n", CASES, tmp_path, timeout_s=60, cpu_s=3)
    assert not r.ok and r.failure_type == "runtime" and ("SIGXCPU" in r.error or "SIGKILL" in r.error)


@pytest.mark.parametrize("path", ["/", "/board", "/dashboard", "/static/archivo-latin.woff2"])
def test_pages_cannot_be_framed_and_load_nothing_from_elsewhere(path):
    h = TestClient(server.app).get(path).headers
    csp = h["content-security-policy"]
    assert "frame-ancestors 'none'" in csp and "default-src 'self'" in csp and "connect-src 'self'" in csp
    assert "http" not in csp and "*" not in csp
    assert h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff"
    assert h["referrer-policy"] == "same-origin"


def test_refused_requests_carry_the_headers_too():
    r = TestClient(server.app).post("/runs", json={}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403 and r.headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize("field", ["spec_sha256", "operator_module_sha256"])
def test_a_kernel_fails_when_its_operator_definition_changed_after_approval(field, monkeypatch):
    """Loosening a tolerance in the spec must not let an old certificate vouch for the new rules."""
    from agneskernel import verify

    folder = next(f for f in approved_folders(REPO / "kernels" / "approved") if f.parent.name == "gelu")
    assert verify_dir(folder, _repo_key()).ok
    p = json.loads((folder / "certificate.json").read_text())["certificate"]
    now = {"spec_sha256": p["spec_sha256"], "operator_module_sha256": p["operator_module_sha256"], field: "0" * 64}
    monkeypatch.setattr(verify, "verify_dir", lambda f: verify_dir(f, _repo_key()))
    monkeypatch.setattr(verify, "_spec_hashes", lambda op: (now["spec_sha256"], now["operator_module_sha256"]))
    v = check_approved(folder, bench=False)
    assert not v.ok and v.stage == "certificate" and "changed since it was approved" in v.problems[0]


def test_every_approved_kernel_matches_todays_operator_definition():
    from agneskernel.certify import _spec_hashes
    for f in approved_folders(REPO / "kernels" / "approved"):
        p = json.loads((f / "certificate.json").read_text())["certificate"]
        assert _spec_hashes(p["operator"]) == (p["spec_sha256"], p["operator_module_sha256"]), f


def _repo_key():
    from agneskernel.certify import _load_public
    return _load_public(REPO / "keys" / "public.pem")


def test_github_actions_are_pinned_to_exact_commits():
    import re
    for wf in (REPO / ".github" / "workflows").glob("*.yml"):
        uses = re.findall(r"uses:\s*(\S+)", wf.read_text())
        assert uses and all(re.search(r"@[0-9a-f]{40}$", u) for u in uses), (wf.name, uses)
        assert "-c constraints.txt" in wf.read_text(), wf.name


def test_every_direct_dependency_has_an_exact_version():
    import re
    names = {re.split(r"[<>=\[ ]", line)[0].lower() for line in (REPO / "requirements.txt").read_text().splitlines()
             if line.strip() and not line.startswith("#")}
    pins = {line.split("==")[0].lower() for line in (REPO / "constraints.txt").read_text().splitlines()
            if "==" in line}
    assert names <= pins, names - pins
