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


def test_square_brackets_in_an_error_are_printed_not_read_as_formatting(tmp_path, capsys):
    """Error text is full of them (`x[i]`). Unescaped, Rich dropped `[i]` silently and crashed on `[/i]`."""
    kernel = tmp_path / "k.py"
    kernel.write_text('def kernel(x):\n    raise ValueError("no room for out[i] in [/x]")\n')
    assert main(["run", "softmax", "--code-file", str(kernel)]) == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "out[i]" in out and "[/x]" in out
