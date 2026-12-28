"""Using approved kernels from another program (library.py) and the array size from which they win (sizes.py).

The kernels and public key are the real, committed ones: what is tested is that they load, give the
reference's answer everywhere, and are refused the moment something about them is not right."""

import json
import os
import shutil
import subprocess
import sys
import tomllib

import numpy as np
import pytest

from agneskernel import library, sizes
from agneskernel.certify import REPO, approved_folders
from agneskernel.cli import main
from agneskernel.registry import discover, get_operator
from agneskernel.roofline import machine_name
from agneskernel.sizes import KernelSizes, Point, SizeResults

REAL = REPO / "kernels" / "approved"


@pytest.fixture(autouse=True)
def approved(tmp_path, monkeypatch):
    """A copy of the approved kernels that a test may damage, and no measured sizes."""
    shutil.copytree(REAL, tmp_path / "approved", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setenv("AGNES_APPROVED_DIR", str(tmp_path / "approved"))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(REPO / "keys" / "public.pem"))
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path / "approved"


def point(shape: list[int], nbytes: int, speedup: float, low: float) -> Point:
    return Point(shape=shape, bytes_moved=nbytes, baseline_ns=1e6, kernel_ns=1e6 / speedup, speedup=speedup,
                 ci95=(low, speedup + 0.1))


def save_sizes(approved, tmp_path, points: list[Point], machine: str | None = None) -> None:
    sha = json.loads((approved / "softmax/float32/certificate.json").read_text())["certificate"]["kernel_sha256"]
    (tmp_path / "results").mkdir(exist_ok=True)
    (tmp_path / "results" / "sizes.json").write_text(SizeResults(
        machine=machine or machine_name(), generated_at="now", kernels=[KernelSizes(
            operator="softmax", dtype="float32", kernel_sha256=sha, baseline="NumPy", threads=4,
            points=points)]).model_dump_json())


@pytest.mark.parametrize("folder", approved_folders(REAL), ids=lambda f: f"{f.parent.name}-{f.name}")
def test_every_approved_kernel_loads_and_answers_like_the_reference(folder):
    op = get_operator(folder.parent.name)
    fast = library.load(op.spec.name)
    shape = op.spec.shapes[1]
    for case in op.module.make_cases(np.dtype(folder.name), tuple(shape), np.random.default_rng(5))[:3]:
        assert fast.choose(*case.args)[0] == "kernel"
        got, want = fast(*case.args), op.module.reference(*case.args)
        assert got.dtype == want.dtype and got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=5e-4 * np.nanmax(np.abs(want), initial=0))


def test_everything_without_evidence_goes_to_the_reference():
    softmax, x = library.load("softmax"), np.random.default_rng(0).normal(size=(8, 16))
    ref = get_operator("softmax").module.reference
    for args, why in ((x.astype(np.float16), "no approved kernel for float16"),
                      (np.arange(12).reshape(3, 4), "no approved kernel for these inputs"),
                      (x[None].astype(np.float32), "not tested on inputs of this kind"),
                      (x.astype(np.float32).astype(">f4"), "not tested on inputs of this kind"),
                      (np.ma.masked_array(x.astype(np.float32), mask=x > 0), "not tested on inputs of this kind"),
                      (np.empty((0, 16), dtype=np.float32), "not tested on inputs of this kind")):
        assert softmax.choose(args)[0] == "reference"
        assert why in softmax.choose(args)[1]
    np.testing.assert_array_equal(softmax(x.astype(np.float16)), ref(x.astype(np.float16)))


def test_small_arrays_go_to_the_reference_where_that_was_measured(approved, tmp_path):
    x = np.zeros((64, 64), dtype=np.float32)
    nbytes = get_operator("softmax").module.bytes_moved(x)
    small, big = point([8, 8], nbytes // 8, 0.2, 0.1), point([512, 512], nbytes * 8, 2.0, 1.9)
    save_sizes(approved, tmp_path, [small, point([64, 64], nbytes, 1.5, 1.4), big])
    softmax = library.load("softmax")
    assert softmax.choose(x)[0] == "kernel" and softmax.choose(x[:32])[0] == "reference"
    save_sizes(approved, tmp_path, [small, point([64, 64], nbytes, 1.05, 0.98), big])      # its interval includes 1x
    where, why = library.load("softmax").choose(x)
    assert where == "reference" and "too small" in why
    save_sizes(approved, tmp_path, [point([512, 512], nbytes * 8, 0.9, 0.8)])              # never faster here
    assert library.load("softmax").choose(np.zeros((4096, 4096), dtype=np.float32))[0] == "reference"
    save_sizes(approved, tmp_path, [big], machine="some other laptop")                     # says nothing about this one
    assert library.load("softmax").choose(x)[0] == "kernel"


@pytest.mark.parametrize("damage, expect", [
    (lambda f: (f / "kernel.py").write_text((f / "kernel.py").read_text() + "\n# x\n"), "hash mismatch"),
    (lambda f: (f / "certificate.json").unlink(), "unsigned"),
    (lambda f: (f / "certificate.json").write_text((f / "certificate.json").read_text().replace(
        '"speedup": ', '"speedup": 1', 1)), "does not match"),
], ids=["changed kernel", "no certificate", "inflated speed"])
def test_a_kernel_that_does_not_check_out_is_never_run(approved, damage, expect):
    damage(approved / "softmax" / "float32")
    with pytest.raises(library.NotApproved, match=expect):
        library.load("softmax")


def test_a_changed_operator_definition_and_a_missing_kernel_are_refused(monkeypatch):
    with pytest.raises(library.NotApproved, match="no approved kernel for pairdist"):
        library.load("pairdist")
    monkeypatch.setattr(library, "_spec_hashes", lambda op: ("0" * 64, "0" * 64))
    with pytest.raises(library.NotApproved, match="changed since this kernel was approved"):
        library.load("softmax")


# --- from what size on ------------------------------------------------------------------------------

def test_faster_from_needs_every_larger_size_to_be_faster_too():
    k = KernelSizes(operator="o", dtype="float32", kernel_sha256="0" * 64, baseline="NumPy", threads=1, points=[
        point([1], 1, 3.0, 2.9), point([2], 2, 1.0, 0.9), point([3], 3, 1.5, 1.2), point([4], 4, 2.0, 1.8)])
    assert k.faster_from.shape == [3]          # the lucky smallest size does not count
    k.points[-1] = point([4], 4, 1.01, 0.99)
    assert k.faster_from is None and "not clearly faster at any size" in sizes.describe(k)


@pytest.mark.parametrize("name", discover()[0])
def test_sizes_shrink_to_shapes_the_operator_accepts(name):
    op = get_operator(name)
    shapes = sizes.shapes_to_try(op.spec)
    counts = [int(np.prod(s)) for s in shapes]
    assert shapes[-1] == op.spec.largest_shape and counts == sorted(counts) and len(shapes) >= 6
    args = op.module.make_cases(np.dtype("float64"), tuple(shapes[0]), np.random.default_rng(0))[0].args
    assert np.isfinite(op.module.reference(*args)).all()


def test_the_sweep_measures_and_saves(approved, tmp_path, monkeypatch, capsys):
    for op in approved.iterdir():
        if op.name != "stencil5":
            shutil.rmtree(op)
    shutil.rmtree(approved / "stencil5" / "float64")

    monkeypatch.setattr(sizes, "shapes_to_try", lambda spec: [[16, 16], [256, 256]])
    assert main(["sizes"]) == 0
    saved = sizes.load()
    (k,) = saved.kernels
    assert (k.operator, k.dtype, saved.machine) == ("stencil5", "float32", machine_name())
    assert [p.shape for p in k.points] == [[16, 16], [256, 256]] and all(p.ci95[0] <= p.speedup for p in k.points)
    assert "stencil5/float32" in capsys.readouterr().out


def test_the_sweep_skips_a_kernel_that_is_wrong(approved, monkeypatch):
    monkeypatch.setattr(sizes, "verify_dir", lambda f: type("C", (), {"ok": True, "operator": "stencil5",
                                                                     "dtype": "float32", "problems": []})())
    f = approved / "stencil5" / "float32"
    (f / "kernel.py").write_text((f / "kernel.py").read_text().replace("0.25", "0.26"))
    with pytest.raises(ValueError, match="no longer passes the accuracy gate"):
        sizes.measure(f)


def test_the_board_shows_the_sizes_of_todays_kernels_only(approved, tmp_path):
    from agneskernel import server

    def table() -> str:
        return server.TEMPLATES.get_template("board.html").render(
            nav="board", rows=[], form={}, savings=None, **server._sizes_context())

    assert "From what array size" not in table()                   # not measured: no empty table
    save_sizes(approved, tmp_path, [point([8, 8], 512, 0.2, 0.1), point([512, 512], 10**6, 2.0, 1.9)])
    html = table()
    assert "512 × 512" in html and "2.00×" in html and "0.20×" in html
    (approved / "softmax/float32/kernel.py").write_text("# another kernel was approved since\n")
    assert "From what array size" not in table()


def test_damaged_size_results_are_ignored(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "sizes.json").write_text("{not json")
    assert sizes.load() is None
    assert library.load("softmax").choose(np.zeros((64, 64), dtype=np.float32))[0] == "kernel"


def test_the_installed_package_works_without_this_repo(tmp_path):
    """Lays the files out as pyproject.toml's wheel does, then uses every kernel from another folder."""
    wheel = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    site = tmp_path / "site"
    shutil.copytree(REPO / "agneskernel", site / "agneskernel", ignore=shutil.ignore_patterns(
        "__pycache__", *(x.removeprefix("agneskernel/") for x in wheel["exclude"])))
    for source, target in wheel["force-include"].items():
        (site / target).parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (REPO / source).is_dir() else shutil.copy)(REPO / source, site / target)
    (tmp_path / ".env").write_text("AGNES_APPROVED_DIR=/nowhere")       # the user's own file, not ours to read
    (tmp_path / "work").mkdir()
    code = f"""
import sys, numpy as np
sys.path.insert(0, {str(site)!r})
import agneskernel
from agneskernel.library import load
from agneskernel.registry import get_operator
assert agneskernel.__path__[0].startswith({str(site)!r}) and not any(m in sys.modules for m in ("openai", "fastapi"))
for name in {sorted({f.parent.name for f in approved_folders()})!r}:
    op = get_operator(name)
    args = op.module.make_cases(np.dtype("float64"), tuple(op.spec.shapes[1]), np.random.default_rng(0))[0].args
    np.testing.assert_allclose(load(name)(*args), op.module.reference(*args), rtol=1e-9, atol=1e-9)
print("all good")
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AGNES_", "PYTHONPATH"))}
    run = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "work", env=env, capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0 and "all good" in run.stdout, run.stderr
