"""CLI smoke test using --code-file, so no API key or network is needed."""

from agneskernel.cli import main
from tests.test_sandbox import GOOD_NUMBA, UNSTABLE_NUMBA


def test_cli_local_good_kernel_exits_zero(tmp_path):
    f = tmp_path / "k.py"
    f.write_text(GOOD_NUMBA)
    assert main(["run", "softmax", "--code-file", str(f), "--dtype", "float32"]) == 0


def test_cli_local_bad_kernel_exits_one(tmp_path):
    f = tmp_path / "k.py"
    f.write_text(UNSTABLE_NUMBA)
    assert main(["run", "softmax", "--code-file", str(f), "--dtype", "float32"]) == 1


def test_cli_without_key_exits_two(monkeypatch):
    monkeypatch.setenv("AGNES_API_KEY", "")
    assert main(["run", "softmax"]) == 2
