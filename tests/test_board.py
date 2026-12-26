"""M11: results board rows, the savings calculator, external results and model comparison.

No network: board rows are built from stored attempts written here, and the model
comparison runs the real pipeline with a fake Agnes client and a fake benchmark.
"""

import json
import math

import pytest
from starlette.requests import Request

from agneskernel import compare_models, roofline, server
from agneskernel.cli import main
from agneskernel.config import get_settings
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.results import load_external, make_row, save_external, verified_speedup
from agneskernel.savings import yearly_savings
from agneskernel.store import AttemptRecord, Store
from agneskernel.verify import Verdict
from tests.test_pipeline_offline import BAD_IMPORT, fake_bench, reply
from tests.test_sandbox import GOOD_NUMBA

SECRET = "sk-test-must-never-reach-the-board"
HERE = "test-machine"


# --- savings ---------------------------------------------------------------------------

def test_savings_matches_the_spec_example():
    s = yearly_savings(1_000_000, 0.2, 1.5)
    assert s.money_saved == pytest.approx(66_666.67, abs=0.01)
    assert s.saving_fraction == pytest.approx(0.2 / 3)
    assert not s.loss and s.kwh_saved is None
    assert "66,667" in s.describe()


def test_a_slowdown_is_reported_as_a_loss():
    s = yearly_savings(1_000_000, 0.5, 0.8)
    assert s.loss and s.money_saved == pytest.approx(-125_000)
    assert "costs 125,000" in s.describe()
    assert yearly_savings(1000, 0.5, 1.0).money_saved == 0


def test_energy_estimate_from_kwh_or_price():
    assert yearly_savings(1000, 0.2, 2.0, bill_kwh=5000).kwh_saved == pytest.approx(500)
    assert yearly_savings(1000, 0.2, 2.0, price_per_kwh=0.25).kwh_saved == pytest.approx(400)
    # kWh given directly wins over a derived estimate
    assert yearly_savings(1000, 0.2, 2.0, price_per_kwh=0.25, bill_kwh=10).kwh_saved == pytest.approx(1)


@pytest.mark.parametrize("bill,share,speedup,kw", [
    (-1, 0.2, 1.5, {}), (1000, 1.2, 1.5, {}), (1000, -0.1, 1.5, {}), (1000, 0.2, 0, {}),
    (1000, 0.2, -2, {}), (1000, 0.2, math.nan, {}), (math.inf, 0.2, 2, {}), ("lots", 0.2, 2, {}),
    (1000, 0.2, 2, {"price_per_kwh": 0}),
])
def test_savings_rejects_impossible_inputs(bill, share, speedup, kw):
    with pytest.raises(ValueError):
        yearly_savings(bill, share, speedup, **kw)


def test_cli_savings(capsys):
    assert main(["savings", "--bill", "1000000", "--share", "0.2", "--speedup", "1.5"]) == 0
    assert "66,667" in capsys.readouterr().out
    assert main(["savings", "--bill", "1000000", "--share", "2", "--speedup", "1.5"]) == 2


# --- rule 5: when the board may show a speedup ---------------------------------------

def bench(speedup: float, ci=(1.4, 1.6), dtype="float32", suspicious=False, roof=True) -> dict:
    r = lambda i, g: {"intensity": i, "achieved_gflops": g, "achieved_gbps": 1.0, "attainable_gflops": 9.0,
                      "pct_of_roofline": 42.0, "pct_of_cache_roof": 30.0}
    t = {"median_ns": 1e6, "p10_ns": 1e6, "p90_ns": 1e6}
    case = {"dtype": dtype, "shape": [4, 4], "baseline": t, "candidate": t, "speedup": speedup,
            "speedup_ci95": list(ci) if ci else None,
            "baseline_roof": r(0.5, 1.0) if roof else None, "candidate_roof": r(0.5, 3.0) if roof else None}
    return {"ok": True, "cases": [case], "speedup": speedup, "suspicious": suspicious,
            "suspicious_reason": "beyond the cache roof" if suspicious else None, "machine": HERE,
            "significant": None if ci is None else ci[0] > 1}


def gate(*cases) -> dict:
    return {"passed": True, "cases": [{"name": n, "max_abs": a, "rel_l2": 1e-7, "max_ulp_cand": u,
                                       "max_ulp_base": 1.0} for n, a, u in cases]}


def test_speedup_shown_only_when_verified_sane_and_significant():
    assert verified_speedup("awaiting_review", bench(1.5), "float32") == (1.5, "")
    assert verified_speedup("approved", bench(1.5), "float32")[0] == 1.5
    s, note = verified_speedup("awaiting_review", bench(1.05, ci=(0.98, 1.1)), "float32")
    assert s is None and "includes 1x" in note
    s, note = verified_speedup("awaiting_review", bench(90.0, ci=(80, 95), suspicious=True), "float32")
    assert s is None and "sanity" in note
    # a failed or unreviewed status never shows a speedup, whatever the benchmark said
    for status in ("rejected", "rejected_slower", "no_significant_speedup", "rejected_sanity", "not_benchmarked"):
        assert verified_speedup(status, bench(2.0), "float32")[0] is None
    assert verified_speedup("awaiting_review", None, "float32") == (None, "not benchmarked")
    assert verified_speedup("awaiting_review", bench(2.0), "float64") == (None, "not benchmarked")


def test_runs_benchmarked_before_m13_keep_their_rule_with_a_note():
    s, note = verified_speedup("awaiting_review", bench(1.8, ci=None), "float32")
    assert s == 1.8 and "no confidence interval" in note
    assert verified_speedup("awaiting_review", bench(0.9, ci=None), "float32")[0] is None


def test_row_takes_the_worst_case_of_its_dtype_only():
    g = gate(("float32/a", 1e-7, 0.5), ("float32/b", 3e-7, float("nan")), ("float64/a", 9.0, 99.0))
    row = make_row(operator="softmax", dtype="float32", source="agnes", status="awaiting_review",
                   gate=g, bench=bench(1.5))
    assert row.max_abs == 3e-7 and row.max_ulp_cand == 0.5 and row.max_ulp_base == 1.0
    assert row.speedup_ci95 == (1.4, 1.6) and row.pct_of_roofline == 42.0
    assert row.roof == {"baseline": {"intensity": 0.5, "gflops": 1.0}, "kernel": {"intensity": 0.5, "gflops": 3.0}}
    rejected = make_row(operator="softmax", dtype="float32", source="agnes", status="rejected",
                        gate=g, bench=bench(1.5))
    assert rejected.speedup is None and rejected.roof is None and rejected.speedup_ci95 is None


# --- store.latest_results ---------------------------------------------------------------

def attempt(rnd, failure=None, g=None, b=None, model="agnes-3.0-flash", tokens=(100, 50), cost=0.001):
    return AttemptRecord(round=rnd, model=model, prompt="[]", response="", code="def kernel(x): pass",
                         failure_type=failure, error="", gate_json=json.dumps(g) if g else None,
                         bench_json=json.dumps(b) if b else None, prompt_tokens=tokens[0],
                         completion_tokens=tokens[1], cost_usd=cost)


def add_run(store, operator, dtypes, status, attempts, final_index=-1) -> int:
    run_id = store.create_run(operator, 1, dtypes, info={"platform": "test-os"})
    ids = [store.add_attempt(run_id, a) for a in attempts]
    store.finish_run(run_id, status, final_attempt_id=ids[final_index] if ids else None)
    return run_id


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "board.db")
    yield s
    s.close()


def fill(store) -> dict:
    """softmax: an older run with both dtypes, a newer float32-only run, then a running and an
    errored run (both must be ignored). stencil5: repaired once, then a human edit."""
    g = gate(("float32/a", 1e-7, 0.5), ("float64/a", 1e-15, 1.0))
    both = {**bench(2.0), "cases": bench(2.0)["cases"] + bench(3.0, dtype="float64")["cases"]}
    old = add_run(store, "softmax", ["float32", "float64"], "awaiting_review", [attempt(0, g=g, b=both)])
    new = add_run(store, "softmax", ["float32"], "no_significant_speedup",
                  [attempt(0, "slower", g=g, b=bench(1.02, ci=(0.97, 1.08)))])
    add_run(store, "softmax", ["float32"], "error", [])
    store.create_run("softmax", 1, ["float32", "float64"], status="running")
    sten = add_run(store, "stencil5", ["float32"], "awaiting_review",
                   [attempt(0, "accuracy", g=g), attempt(1, model="agnes-2.5-flash", g=g, b=bench(4.0), cost=0.0),
                    attempt(2, model="human edit", g=g, b=bench(4.2), tokens=(0, 0), cost=0.0)])
    return {"old": old, "new": new, "stencil": sten}


def test_latest_results_newest_finished_run_per_operator_and_dtype(store):
    ids = fill(store)
    rows = {(r.operator, r.dtype): r for r in store.latest_results()}
    assert set(rows) == {("softmax", "float32"), ("softmax", "float64"), ("stencil5", "float32")}

    f32 = rows[("softmax", "float32")]
    assert f32.run_id == ids["new"] and f32.status == "no_significant_speedup" and f32.speedup is None
    f64 = rows[("softmax", "float64")]   # the newer run did not test float64: it comes from the older one
    assert f64.run_id == ids["old"] and f64.speedup == 3.0 and f64.first_try_pass and f64.repair_rounds == 0

    sten = rows[("stencil5", "float32")]
    assert sten.speedup == 4.2 and not sten.first_try_pass
    assert sten.repair_rounds == 1        # the human edit is not a repair round
    assert sten.tokens == 300 and sten.cost_usd == pytest.approx(0.001)
    assert all(r.source == "agnes" for r in rows.values())


def test_board_prefers_the_approved_kernel_but_names_a_newer_failure(store):
    g = gate(("float32/a", 1e-7, 0.5))
    approved = add_run(store, "gelu", ["float32"], "approved", [attempt(0, g=g, b=bench(4.0))])
    failed = add_run(store, "gelu", ["float32"], "rejected", [attempt(0, "accuracy", g=g)])
    row, = store.latest_results()
    assert row.run_id == approved and row.speedup == 4.0
    assert row.note == f"newer run #{failed}: rejected"


# --- external kernels -------------------------------------------------------------------

def test_external_results_round_trip_and_survive_a_damaged_file(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(tmp_path))
    good = Verdict("chatgpt/softmax.py", operator="softmax", status="verified",
                   gate=gate(("float32/a", 1e-7, 0.5)), bench=bench(2.5))
    bad = Verdict("gemini/softmax.py", operator="softmax", status="rejected", gate=gate(("float32/a", 1.0, 900.0)))
    header = Verdict("x/broken.py").fail("header", "no OPERATOR header")
    save_external([good, bad, header], HERE)
    rows = {r.source: r for r in load_external()}
    assert set(rows) == {"chatgpt", "gemini"}
    assert rows["chatgpt"].speedup == 2.5 and rows["chatgpt"].run_id == 0
    assert rows["gemini"].speedup is None and rows["gemini"].note == "no kernel passed the checks"
    (tmp_path / "external.json").write_text("{not json")
    assert load_external() == []


# --- the /board page --------------------------------------------------------------------

PEAKS = roofline.Peaks(machine=HERE, bandwidth_gbps={"8": 150.0, "1024": 100.0},
                       peak_gflops={"float32": 1000.0, "float64": 500.0})


@pytest.fixture
def board_store(tmp_path, monkeypatch):
    """The server's own database (it opens AGNES_DB_PATH), on a fake machine with known peaks."""
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "server.db"))
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("AGNES_API_KEY", SECRET)
    monkeypatch.setattr(roofline, "machine_name", lambda: HERE)
    monkeypatch.setattr(roofline, "machine_peaks", lambda: PEAKS)
    s = Store(get_settings().db_path)
    yield s
    s.close()


def board_html(query: str = "") -> str:
    req = Request({"type": "http", "method": "GET", "path": "/board", "headers": [],
                   "query_string": query.encode()})
    return server.board_page(req).body.decode()


def test_board_without_runs_says_how_to_start(board_store):
    html = board_html()
    assert "No finished runs yet" in html and "66,667 / year" in html and "Not run yet" in html


def test_board_page_shows_rows_roofline_and_calculator(board_store):
    ids = fill(board_store)
    html = board_html()
    assert 'id="board-table"' in html and "4.20×" in html and "3.00×" in html
    assert "1.40–1.60" in html                                  # the CI next to every speedup
    assert "includes 1x" in html                                # why softmax float32 has none
    assert f'href="/runs/{ids["stencil"]}/page"' in html
    assert "<svg" in html and "All verified kernels" in html   # the roofline of every verified kernel
    assert "66,667 / year" in html                              # default calculator example
    assert SECRET not in html and "proven" not in html.lower()


def test_board_calculator_reads_the_query_and_reports_errors(board_store):
    fill(board_store)
    assert "costs 125,000" in board_html("bill=1000000&share=0.5&speedup=0.8")
    assert "−125,000 / year" in board_html("bill=1000000&share=0.5&speedup=0.8")
    assert "at most 1" in board_html("bill=1000&share=7&speedup=2")
    # picking a verified speedup from the board overrides the typed one
    html = board_html("bill=1000000&share=0.2&speedup=9&pick=stencil5/float32/agnes")
    assert "A 4.2x speedup" in html and 'value="stencil5/float32/agnes" selected' in html
    # a pick that is not a verified row is ignored (the typed speedup is used)
    assert "A 9x speedup" in board_html("bill=1&share=0.2&speedup=9&pick=softmax/float32/agnes")


def test_board_roofline_skips_points_from_another_machine(board_store):
    rows = [make_row(operator="softmax", dtype="float32", source="agnes", status="approved",
                     gate=None, bench={**bench(2.0), "machine": "someone-else"}, machine="someone-else")]
    svg, elsewhere = server.board_roofline_svg(rows)
    assert svg is None and elsewhere == 1


def test_board_lists_external_kernels_next_to_agnes(board_store):
    fill(board_store)
    before = server.board_context(board_store)
    save_external([Verdict("chatgpt/stencil5.py", operator="stencil5", status="verified",
                           gate=gate(("float32/a", 1e-7, 0.5)), bench=bench(3.3))], HERE)
    html = board_html()
    assert "chatgpt" in html and "3.30×" in html
    after = server.board_context(board_store)        # a kernel someone wrote by hand never improves Agnes's numbers
    assert len(after["rows"]) == len(before["rows"]) + 1
    assert after["geo_speedup"] == before["geo_speedup"] and after["agnes_faster"] == before["agnes_faster"]


def test_cli_board(board_store, capsys, monkeypatch):
    from agneskernel import cli

    monkeypatch.setattr(cli.console, "width", 200)
    fill(board_store)
    assert main(["board"]) == 0
    out = capsys.readouterr().out
    assert "stencil5" in out and "4.20x" in out and "includes 1x" in out


# --- model comparison -------------------------------------------------------------------

def test_pairings_and_their_prices():
    s = get_settings()
    a, b = compare_models.pairings(s)
    assert (a.writer_model, a.repair_model) == (s.writer_model, s.repair_model)
    assert (b.writer_model, b.repair_model) == (s.writer_model, s.writer_model)
    sb = compare_models.settings_for(s, b)
    # when the writer model repairs, its repairs are priced as the writer model
    assert sb.repair_model == s.writer_model and sb.repair_price_in == s.writer_price_in
    assert compare_models.settings_for(s, a).repair_price_in == s.repair_price_in


def test_compare_models_alternates_pairings_and_counts_honestly(tmp_path, monkeypatch):
    real_load = compare_models.load_spec
    monkeypatch.setattr(compare_models, "load_spec",
                        lambda name: real_load(name).model_copy(update={"shapes": [[1, 7], [16, 33]]}))
    # Per run, in order: pairing A fails once then is repaired; pairing B passes first try;
    # then A's second run hits an API error; B's second run passes first try.
    scripts = [[reply(BAD_IMPORT), reply(GOOD_NUMBA)], [reply(GOOD_NUMBA)], None, [reply(GOOD_NUMBA)]]
    used_models = []

    class Down:
        def chat(self, role, messages):
            raise RuntimeError("API down")

    def factory(settings):
        used_models.append(settings.repair_model)
        script = scripts.pop(0)
        return Down() if script is None else FakeAgnesClient(script)

    seen = []
    with_store = Store(tmp_path / "cmp.db")
    stats = compare_models.compare(["softmax"], 2, get_settings(), with_store, factory, fake_bench(3.0),
                                   on_run=lambda op, p, rid, st: seen.append((p.label, st)))
    a_label, b_label = (p.label for p in compare_models.pairings(get_settings()))
    assert [lbl for lbl, _ in seen] == [a_label, b_label, a_label, b_label]   # A, B, A, B
    s = get_settings()
    assert used_models == [s.repair_model, s.writer_model, s.repair_model, s.writer_model]
    a, b = stats
    assert (a.n, a.api_errors, a.first_try_pass, a.passed, a.repair_rounds) == (1, 1, 0, 1, [1])
    assert (b.n, b.api_errors, b.first_try_pass, b.passed, b.repair_rounds) == (2, 0, 2, 2, [0, 0])
    assert b.first_try_rate == 1.0 and a.mean_rounds == 1.0 and len(a.run_ids) == 2

    path = compare_models.save(stats, HERE, str(tmp_path / "cmp.db"), tmp_path / "cmp.json")
    data = compare_models.load(path)
    assert data["machine"] == HERE and data["db"] == "cmp.db" and data["rows"][1]["first_try_rate"] == 1.0
    with_store.close()
    with pytest.raises(ValueError):
        compare_models.compare(["softmax"], 0, get_settings(), with_store, factory, fake_bench(3.0))


def test_board_shows_a_saved_comparison(board_store):
    stats = [compare_models.PairingStats(operator="softmax", pairing="3.0 + 2.5 repair", writer_model="w",
                                         repair_model="r", n=3, first_try_pass=2, passed=3,
                                         repair_rounds=[0, 0, 1], cost_usd=0.003, run_ids=[1, 2, 3])]
    compare_models.save(stats, HERE, "compare_models.db")
    html = board_html()
    assert "3.0 + 2.5 repair" in html and "(2/3)" in html and "0.33" in html and "Not run yet" not in html
