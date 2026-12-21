"""M10: the red team. Every hand-planted bug must be caught at its EXPECT stage, mutants are
generated and judged correctly, and every surviving mutant has a written verdict."""

import ast
import json

import pytest

from agneskernel import server
from agneskernel.cli import main
from agneskernel.headers import read_kernel_file
from agneskernel.inputs import generate_cases
from agneskernel.pipeline import evaluate_code
from agneskernel.redteam import mutate, runner
from agneskernel.registry import get_operator
from tests.test_server import page

BUGS = runner.bug_files()
EXAMPLE_OPS = sorted(p.stem for p in mutate.EXAMPLES_DIR.glob("*.py"))


def test_there_are_at_least_twenty_planted_bugs_with_valid_headers():
    assert len(BUGS) >= 20
    for f in BUGS:
        _, h = read_kernel_file(f, ("OPERATOR", "BUG", "EXPECT"))
        assert h["EXPECT"].strip() in runner.STAGES, f.name
        assert get_operator(h["OPERATOR"].strip()), f.name
        assert f.name.startswith(h["OPERATOR"].strip() + "_"), f"{f.name}: name it <operator>_<bug>.py"
    stages = {read_kernel_file(f, ("EXPECT",))[1]["EXPECT"].strip() for f in BUGS}
    assert stages == {"safety", "gate", "sanity"}  # every stage is exercised


@pytest.mark.parametrize("path", BUGS, ids=[p.stem for p in BUGS])
def test_every_planted_bug_is_caught_at_its_expected_stage(path):
    r = runner.run_bug(path)
    assert r.caught, (f"{r.file} ({r.bug}) was meant to be caught at '{r.expect}' but "
                      f"{'slipped through every check' if r.caught_at is None else 'was caught at ' + r.caught_at}"
                      f" (seed {r.seed})")


# --- mutants ------------------------------------------------------------------------------

def test_mutants_are_distinct_valid_programs_with_stable_ids():
    assert {"softmax", "spmm_csr", "stencil5", "layernorm", "rmsnorm", "gelu"} <= set(EXAMPLE_OPS)
    for op in EXAMPLE_OPS:
        source = (mutate.EXAMPLES_DIR / f"{op}.py").read_text()
        original = ast.unparse(ast.parse(source))
        ms = mutate.generate_mutants(op)
        assert len(ms) >= 15, op
        codes = [m.code for m in ms]
        assert len(set(codes)) == len(codes) and original not in codes
        for m in ms:
            ast.parse(m.code)
            assert "fastmath" not in m.code and m.description.startswith("line ")
        assert [m.id for m in ms] == [m.id for m in mutate.generate_mutants(op)]  # deterministic


def test_each_mutation_operator_is_used():
    source = '''
import numpy as np
from numba import njit

@njit(cache=False)
def kernel(x):
    s = 0.0
    for i in range(1, x.shape[0]):
        if x[i] < 2.5:
            s += x[i] * 2 + 1
    return s - 1
'''
    ds = [m.description for m in mutate.generate_mutants("softmax", source)]
    for want in ("`+` -> `-`", "`*` -> `/`", "drop the right term", "`+=` -> `=`", "`+=` -> `-=`",
                 "`<` -> `<=`", "range bound 1 +1", "range bound 2 -1", "constant 2.5 -> 5.0", "constant 0.0 -> 1.0"):
        assert any(want in d for d in ds), want
    assert not any("cache" in d or "False" in d for d in ds)  # decorators are never mutated


def test_a_killed_and_a_surviving_mutant_are_told_apart():
    ms = mutate.generate_mutants("spmm_csr")
    killer = next(m for m in ms if "`+=` -> `=`" in m.description)
    report = mutate.run_mutants("spmm_csr", [killer], seed=11, workers=1)
    assert report.killed == 1 and report.results[0].failure_type == "accuracy"
    same = mutate.Mutant("spmm_csr", 0, 1, "line 1: no-op", (mutate.EXAMPLES_DIR / "spmm_csr.py").read_text())
    report = mutate.run_mutants("spmm_csr", [same], seed=11, workers=1)
    r = report.results[0]
    assert not r.killed and len(r.seeds) == 1 + mutate.EXTRA_SEEDS  # survivors get two more fresh seeds
    assert report.score == 0.0 and report.survivors == [r]


def test_the_max_loop_mutant_found_by_m10_is_now_killed_by_the_spike_case():
    """Regression for the gate gap M10 found: a softmax max that skips the last column."""
    m = next(m for m in mutate.generate_mutants("softmax") if m.id == "softmax:1863afe4a4")
    assert "range bound 1 -1" in m.description and "for j in range(n):" in m.description
    spec = get_operator("softmax").spec
    ev = evaluate_code(m.code, spec, generate_cases(spec, 5), seed=5)
    assert not ev.passed and any(not c.passed and "spike" in c.name for c in ev.gate.cases)


def test_every_triage_entry_names_a_current_mutant_and_has_a_reason():
    triage = mutate.load_triage()
    current = {m.id for op in EXAMPLE_OPS for m in mutate.generate_mutants(op)}
    stale = set(triage) - current
    assert not stale, f"survivors.yaml names mutants that no longer exist (example kernel changed?): {stale}"
    assert all(t["verdict"] in mutate.VERDICTS and t["reason"].strip() for t in triage.values())


def test_triage_file_rejects_a_verdict_without_a_reason(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("softmax:abc:\n  verdict: equivalent\n  reason: ''\n")
    with pytest.raises(ValueError, match="needs a reason"):
        mutate.load_triage(p)
    p.write_text("softmax:abc:\n  verdict: probably fine\n  reason: trust me\n")
    with pytest.raises(ValueError, match="verdict must be"):
        mutate.load_triage(p)


# --- CLI, saved results and the /redteam page ---------------------------------------------

def _fake_report(op, survivor_code="x = 1"):
    m = mutate.Mutant(op, 0, 3, "line 3: `+` -> `-` in `a + b`", survivor_code)
    k = mutate.Mutant(op, 1, 4, "line 4: constant 1 -> 2 in `1`", "x = 2")
    return mutate.MutationReport(op, 42, [mutate.MutantResult(m, False, None, [42, 1, 2]),
                                          mutate.MutantResult(k, True, "accuracy", [42])])


def test_cli_redteam_fails_on_an_untriaged_survivor_and_saves_results(tmp_path, monkeypatch, capsys):
    out = tmp_path / "latest.json"
    monkeypatch.setenv("AGNES_REDTEAM_RESULTS", str(out))
    monkeypatch.setattr(mutate, "run_mutants", lambda op, ms, workers=4: _fake_report(op))
    assert main(["redteam", "--no-bugs", "--operator", "spmm_csr"]) == 1
    text = capsys.readouterr().out
    assert "UNTRIAGED" in text and "mutation score 50%" in text
    data = json.loads(out.read_text())
    csr = data["mutation"]["spmm_csr"]
    assert csr["killed"] == 1 and csr["survivors"][0]["verdict"] is None


def test_cli_redteam_passes_when_every_survivor_is_triaged(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_REDTEAM_RESULTS", str(tmp_path / "latest.json"))
    report = _fake_report("spmm_csr")
    sid = report.survivors[0].mutant.id
    monkeypatch.setattr(mutate, "run_mutants", lambda op, ms, workers=4: report)
    monkeypatch.setattr(mutate, "load_triage", lambda: {sid: {"verdict": "equivalent", "reason": "same output"}})
    assert main(["redteam", "--no-bugs", "--operator", "spmm_csr"]) == 0


def test_partial_runs_merge_into_the_saved_results(tmp_path):
    path = tmp_path / "latest.json"
    runner.save_results({"bugs": {"caught": 3, "total": 3, "bugs": []}, "mutation": {}}, path)
    runner.save_results({"bugs": None, "mutation": {"softmax": runner.mutation_summary(_fake_report("softmax"), {})}},
                        path)
    data = runner.load_results(path)
    assert data["bugs"]["caught"] == 3 and "softmax" in data["mutation"] and data["machine"]


def test_redteam_page_with_and_without_results(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_REDTEAM_RESULTS", str(tmp_path / "none.json"))
    assert "No red-team results yet" in server.redteam_page(page("/redteam")).body.decode()
    path = tmp_path / "latest.json"
    monkeypatch.setenv("AGNES_REDTEAM_RESULTS", str(path))
    bug = runner.BugResult("softmax_x.py", "softmax", "forgets the max", "gate", "gate", "accuracy", 7)
    slipped = runner.BugResult("softmax_y.py", "softmax", "subtle", "gate", None, None, 8)
    runner.save_results({"bugs": runner.bug_summary([bug, slipped]),
                         "mutation": {"softmax": runner.mutation_summary(_fake_report("softmax"), {})}}, path)
    html = server.redteam_page(page("/redteam")).body.decode()
    assert "1 / 2" in html and "slipped through" in html and "forgets the max" in html
    assert "50%" in html and "untriaged" in html and "Not triaged yet" in html
