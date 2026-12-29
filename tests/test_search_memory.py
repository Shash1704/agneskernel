"""M16: best-of-N, the speed round, the repair memory and its on/off experiment (all offline)."""

from __future__ import annotations

import json
import threading
import time

import numpy as np
import pytest

from agneskernel import cli, memory, server
from agneskernel import memory_experiment as me
from agneskernel.agnes_client import AgnesClient
from agneskernel.compare_models import PairingStats
from agneskernel.config import get_settings
from agneskernel.failures import how_far
from agneskernel.fake_client import FakeAgnesClient, ReplayClient
from agneskernel.pipeline import ask_all
from agneskernel.store import Store
from agneskernel.ui import pipeline_graph
from tests.test_pipeline_offline import BAD_IMPORT, fake_bench, reply, run, spec, store  # noqa: F401 (fixtures)
from tests.test_sandbox import GOOD_NUMBA, UNSTABLE_NUMBA
from tests.test_server import isolated, page, start_and_finish, use_fake  # noqa: F401 (autouse)

A, B, C = (GOOD_NUMBA + f"\n# version {v}\n" for v in "ABC")


# --- best-of-N ------------------------------------------------------------------------------

def test_the_fastest_accepted_kernel_is_kept_and_timed_again(spec, store):  # noqa: F811
    notes, bench = [], fake_bench(2.0, 3.0, 2.8)             # A, C, then C again
    res = run(spec, FakeAgnesClient([reply(A), reply(BAD_IMPORT), reply(C)]), store, ["float32"], candidates=3,
              benchmark=bench, on_note=notes.append)
    assert res.status == "awaiting_review" and res.final_code == C
    assert [c.split("# version ")[-1].strip() for c in bench.seen] == ["A", "C", "C"]
    rows = store.attempts(res.run_id)
    assert [(a["round"], a["candidate"], a["failure_type"]) for a in rows] == [(0, 0, None), (0, 1, "compile"),
                                                                              (0, 2, None)]
    assert store.get_run(res.run_id)["final_attempt_id"] == rows[2]["id"]
    # The second measurement is the one stored and reported: the first was picked for being high.
    assert json.loads(rows[2]["bench_json"])["speedup"] == res.final_eval.bench.speedup == 2.8
    assert "timed again" in notes[0] and "2.80x (first 3.00x)" in notes[0]
    assert json.loads(store.get_run(res.run_id)["notes"]) == notes == res.notes


def test_a_lucky_winner_loses_its_place(spec, store):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(A), reply(B)]), store, ["float32"], candidates=2,
              benchmark=fake_bench(1.5, 3.0, 0.9, 1.4))      # B wins once, is slower when timed again; then A
    assert res.final_code == A and res.final_eval.bench.speedup == 1.4
    assert [a.failure_type for a in res.attempts] == [None, "slower"]
    assert store.attempts(res.run_id)[1]["failure_type"] == "slower"


def test_when_no_winner_survives_the_second_timing_nothing_is_accepted(spec, store):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(A), reply(A)]), store, ["float32"], candidates=2, max_repairs=0,
              benchmark=fake_bench(1.2, 0.9))
    assert res.status == "rejected_slower" and res.final_code is None
    assert [a.failure_type for a in res.attempts] == ["slower", "slower"]


def test_identical_candidates_are_checked_once_and_a_single_winner_is_not_retimed(spec, store):  # noqa: F811
    bench = fake_bench(2.0)
    run(spec, FakeAgnesClient([reply(BAD_IMPORT), reply(BAD_IMPORT), reply(A)]), store, ["float32"], candidates=3,
        benchmark=bench)
    assert bench.seen == [A]


def test_the_next_round_repairs_the_candidate_that_got_furthest(spec, store):  # noqa: F811
    fake = FakeAgnesClient([reply(BAD_IMPORT), reply(UNSTABLE_NUMBA), "no code", reply(GOOD_NUMBA), "", ""])
    res = run(spec, fake, store, ["float32"], candidates=3)
    assert res.status == "awaiting_review"
    rows = store.attempts(res.run_id)
    assert {a["base_id"] for a in rows[3:]} == {rows[1]["id"]} and {a["kind"] for a in rows[3:]} == {"repair"}
    assert all("Failure type: accuracy" in m[-1]["content"] for _, m in fake.calls[3:])


def test_candidates_get_different_prompts_and_the_first_is_the_plain_one(spec, store):  # noqa: F811
    fake = FakeAgnesClient([reply(A)] * 3)
    run(spec, fake, store, ["float32"], candidates=3)
    texts = [m[-1]["content"] for _, m in fake.calls]
    assert len(set(texts)) == 3 and "Emphasis" not in texts[0] and all("Emphasis" in t for t in texts[1:])


def test_one_lost_reply_does_not_end_the_run(spec, store):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(GOOD_NUMBA)]), store, ["float32"], candidates=2)   # the 2nd call raises
    assert res.status == "awaiting_review" and "candidate 2 of 2 never arrived" in res.notes[0]


class Slow:
    parallel = True

    def __init__(self):
        self.budgets, self.names = [], set()

    def chat(self, role, messages):
        from agneskernel.budget import remaining
        self.budgets.append(remaining())
        self.names.add(threading.current_thread().name)
        time.sleep(0.3)
        if messages == "bad":
            raise RuntimeError("down")
        return messages


def test_requests_go_out_together_keep_their_order_and_leave_time_to_check():
    from agneskernel.budget import time_budget

    client, start = Slow(), time.monotonic()
    with time_budget(200):
        out = ask_all(client, "writer", ["a", "bad", "c"])
    assert time.monotonic() - start < 0.8 and len(client.names) == 3
    assert out[0] == "a" and isinstance(out[1], RuntimeError) and out[2] == "c"
    assert all(130 < b <= 140 for b in client.budgets)        # 200 s minus the 60 s kept for checking
    assert AgnesClient.parallel and not getattr(FakeAgnesClient([]), "parallel", False)


# --- speed round ------------------------------------------------------------------------------

def test_a_correct_but_slow_kernel_gets_a_speed_round_with_timings(spec, store):  # noqa: F811
    fake = FakeAgnesClient([reply(A), reply(B)])
    res = run(spec, fake, store, ["float32"], benchmark=fake_bench(0.7, 1.8))
    assert res.status == "awaiting_review" and [a.kind for a in res.attempts] == ["write", "speed"]
    prompt = fake.calls[1][1][-1]["content"]
    assert "0.70x" in prompt and "already accurate enough. Make it faster" in prompt and "Fix the problem" not in prompt


def test_timing_details_point_at_useless_threads():
    from agneskernel.prompts import timing_details

    b = fake_bench(0.8)("", None, None, 0)
    b.threads, b.single_thread = 8, fake_bench(0.75)("", None, None, 0)
    assert "8 threads are only 1.1x as fast as one" in timing_details(b)


# --- memory -------------------------------------------------------------------------------------

def failed_then_fixed(spec, store, bad=BAD_IMPORT, good=GOOD_NUMBA, **kw):  # noqa: F811
    fake = FakeAgnesClient([reply(bad), reply(good)])
    return run(spec, fake, store, ["float32"], memory=True, **kw), fake


def test_a_repair_is_remembered_once_and_shown_next_time(spec, store):  # noqa: F811
    first, fake = failed_then_fixed(spec, store)
    assert "Similar failures" not in fake.calls[1][1][-1]["content"]          # nothing to remember yet
    (r,) = store.repairs()
    assert (r["operator"], r["failure_type"], r["outcome"]) == ("softmax", "compile", "fixed")
    assert r["run_id"] == first.run_id
    assert "-from numba import njit, prange, cgutils" in r["diff"] and "agneskernel_" not in r["error"]
    assert memory.learn(store, first.run_id) == 0                             # learning again adds nothing

    second, fake = failed_then_fixed(spec, store)
    assert "Similar failures" not in fake.calls[0][1][-1]["content"]          # never in the write prompt
    prompt = fake.calls[1][1][-1]["content"]
    assert "Example 1 (operator softmax, failure type compile, fixed)" in prompt and "```diff" in prompt
    shown = json.loads(store.attempts(second.run_id)[1]["memory_json"])
    assert shown[0]["id"] == r["id"] and shown[0]["similarity"] > 0.9


def test_memory_off_neither_reads_nor_writes(spec, store):  # noqa: F811
    failed_then_fixed(spec, store)
    fake = FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)])
    run(spec, fake, store, ["float32"])
    assert "Similar failures" not in fake.calls[1][1][-1]["content"] and len(store.repairs()) == 1


def test_only_progress_is_remembered(spec, store):  # noqa: F811
    run(spec, FakeAgnesClient([reply(UNSTABLE_NUMBA), reply(BAD_IMPORT)]), store, ["float32"], memory=True,
        max_repairs=1)
    assert store.repairs() == []                                              # accuracy -> compile is a step back
    run(spec, FakeAgnesClient([reply(BAD_IMPORT), reply(UNSTABLE_NUMBA)]), store, ["float32"], memory=True,
        max_repairs=1)
    assert [r["outcome"] for r in store.repairs()] == ["advanced to accuracy"]


def test_rejected_runs_old_gates_and_human_edits_teach_nothing(spec, store):  # noqa: F811
    res, _ = failed_then_fixed(spec, store)
    store.set_status(res.run_id, "rejected_by_reviewer")
    assert store.repairs() == [] and memory.similar(store, "softmax", "compile", "cgutils") == []
    old = run(spec, FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)]), store, ["float32"])
    fixed = store.attempts(old.run_id)[1]
    gate = json.loads(fixed["gate_json"])
    for case in gate["cases"]:
        case.pop("check")                                                     # a report from before M12
    store.conn.execute("UPDATE attempts SET gate_json = ?, base_id = NULL, kind = '' WHERE id = ?",
                       (json.dumps(gate), fixed["id"]))
    assert memory.learn(store, old.run_id) == 0
    store.conn.execute("UPDATE attempts SET gate_json = ?, model = 'human edit' WHERE id = ?",
                       (fixed["gate_json"], fixed["id"]))
    assert memory.learn(store, old.run_id) == 0
    store.conn.execute("UPDATE attempts SET model = 'agnes' WHERE id = ?", (fixed["id"],))
    assert memory.learn(store, old.run_id) == 1                               # no base_id: the round before


def test_retrieval_prefers_the_same_kind_of_failure():
    q = memory.words("gelu", "compile", "cannot import name cgutils from numba")
    docs = [memory.words("gelu", "accuracy", "worst case large_pos max_abs rel_l2"),
            memory.words("softmax", "compile", "cannot import name cgutils from numba"),
            memory.words("spmm_csr", "compile", "Use of unsupported NumPy function keepdims")]
    s = memory.cosine_scores(q, docs)
    assert np.argsort(-s).tolist() == [1, 2, 0] and 0 <= s.min() and s.max() <= 1 + 1e-12
    assert memory.cosine_scores(q, [q])[0] == pytest.approx(1.0)
    assert memory.cosine_scores(q, []).size == 0 and memory.cosine_scores([], [[]]).tolist() == [0.0]


def test_at_most_three_different_examples_and_none_from_this_run(store):  # noqa: F811
    for i in range(6):
        store.add_repair({"run_id": i, "from_attempt": i, "to_attempt": 100 + i, "operator": "softmax",
                          "failure_type": "compile", "error": "cgutils", "residual": "", "diff": f"d{i // 2}",
                          "outcome": "fixed", "created_at": "now"})
    got = memory.similar(store, "softmax", "compile", "cgutils", exclude_run=5)
    assert len(got) == 3 and len({r.diff for r in got}) == 3 and all(r.run_id != 5 for r in got)
    assert memory.similar(store, "zzz", "syntax", "completely different words") == []


def test_long_diffs_are_cut():
    d = memory.make_diff("\n".join(f"a{i}" for i in range(2000)), "\n".join(f"b{i}" for i in range(2000)))
    assert len(d) < memory.DIFF_LIMIT + 50 and d.endswith("(diff cut here)")


def test_how_far_orders_the_checks():
    order = ["syntax", "safety", "compile", "runtime", "accuracy", "sanity", "slower", None]
    assert [how_far(f) for f in order] == sorted({how_far(f) for f in order})
    assert how_far("runtime", gated=True) > how_far("accuracy", gated=True)


# --- replay, page, CLI -----------------------------------------------------------------------------

def test_replay_asks_for_as_many_kernels_as_each_recorded_round(spec, store):  # noqa: F811
    res = run(spec, FakeAgnesClient([reply(BAD_IMPORT), "x", reply(A)]), store, ["float32"], candidates=2)
    recorded = store.attempts(res.run_id)
    assert [a["round"] for a in recorded] == [0, 0, 1]                         # one reply of round 1 was lost
    again = run(spec, ReplayClient(recorded), store, ["float32"], candidates=2)
    assert again.status == "awaiting_review" and [a.round for a in again.attempts] == [0, 0, 1]


def test_run_page_shows_candidates_notes_and_memory(monkeypatch):
    monkeypatch.setenv("AGNES_CANDIDATES", "2")
    monkeypatch.setenv("AGNES_MEMORY", "1")
    for _ in range(2):
        use_fake(monkeypatch, [reply(BAD_IMPORT), "no code", reply(A), reply(B)])
        run_id = start_and_finish()
    d = server.get_run(run_id)
    assert [a["label"] for a in d["attempts"]] == ["0A", "0B", "1A", "1B"]
    assert [(r["kind"], r["result"], r["accepted"], r["size"]) for r in d["rounds"]] == [
        ("write", "compile", 0, 2), ("repair", "verified", 2, 2)]
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "2 round(s), 4 kernels" in html and "2 of 2 accepted" in html and "timed again" in html
    assert "accepted, not the one kept" in html and "similar past repair(s)" in html
    graph = server.run_page_context(Store(get_settings().db_path), run_id)["graph"]     # the page has other diagrams
    assert graph.count('class="round review pending"') == 1 and graph.count("starts from 0") == 1
    assert "2 different Numba kernels" in html


def test_graph_survives_a_sanity_failure():
    a = {"id": 1, "round": 0, "model": "m", "failure_type": "sanity", "code": "x", "gate": None, "bench": None}
    flow = str(pipeline_graph([a, {**a, "id": 2, "round": 1, "base_id": 1, "kind": "repair"}], "rejected", 1))
    assert "Speed not trusted" in flow and "starts from 0" in flow


def test_cli_memory_lists_and_rebuilds(spec, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "m.db"))
    s = Store(tmp_path / "m.db")
    run(spec, FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)]), s, ["float32"])
    s.close()
    assert cli.main(["memory"]) == 0 and "0 repair(s)" in capsys.readouterr().out
    assert cli.main(["memory", "--rebuild"]) == 0 and "1 repair(s)" in capsys.readouterr().out
    assert cli.main(["run", "softmax", "--candidates", "0"]) == 2


# --- the experiment ----------------------------------------------------------------------------------

def test_experiment_alternates_arms_and_only_memory_on_learns(tmp_path, monkeypatch, spec):  # noqa: F811
    monkeypatch.setattr(me, "load_spec", lambda name: spec)
    fakes, seen, st = [], [], Store(tmp_path / "x.db")

    def factory(settings):
        fakes.append(FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)]))
        return fakes[-1]

    stats = me.run_experiment(["softmax"], 2, get_settings(), st, factory, fake_bench(2.0),
                              on_run=lambda op, arm, rid, status: seen.append(arm))
    assert seen == ["memory off", "memory on", "memory on", "memory off"]
    assert ["Similar failures" in f.calls[1][1][-1]["content"] for f in fakes] == [False, False, True, False]
    assert me.prompts_with_examples(st, stats) == (2, 1) and len(st.repairs()) == 2
    off, on = me.totals(stats)
    assert (off.n, off.first_try, off.within_budget, off.needed_repair, off.repaired) == (2, 0, 2, 2, 2)
    assert "not evidence of a difference" in me.verdict([off, on])
    path = me.save(stats, "here", "x.db", 0, (2, 1), tmp_path / "e.json")
    assert me.load(path)["totals"][1]["repaired_ci"][1] == 1.0
    st.close()


def test_verdict_needs_failures_and_can_go_either_way():
    def arm(name, first, passed, n=20):
        return PairingStats(operator="o", pairing=name, writer_model="w", repair_model="r", n=n, first_try_pass=first,
                            passed=passed)
    v = lambda off, on: me.verdict(me.totals([arm("memory off", *off), arm("memory on", *on)]))
    assert "No conclusion" in v((20, 20), (10, 20))
    assert "helped" in v((0, 2), (0, 18)) and "made it worse" in v((0, 18), (0, 2))


def test_wilson_interval_is_sane_at_the_edges():
    assert me.wilson(0, 0) is None
    lo, hi = me.wilson(0, 5)
    assert lo == 0 and 0.4 < hi < 0.5
    lo, hi = me.wilson(8, 10)
    assert (round(lo, 2), round(hi, 2)) == (0.49, 0.94)       # textbook values


def test_experiment_memory_starts_from_a_copy(spec, tmp_path):  # noqa: F811
    main = Store(tmp_path / "main.db")
    run(spec, FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)]), main, ["float32"])
    main.close()
    dst = Store(tmp_path / "exp.db")
    assert me.copy_memory(tmp_path / "main.db", dst) == 1 and dst.repairs()[0]["run_id"] < 0
    assert me.copy_memory(tmp_path / "missing.db", dst) == 0
    dst.close()


def test_board_shows_the_experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(tmp_path))
    html = lambda: server.board_page(page("/board")).body.decode()
    assert "Not measured yet" in html()
    rows = [PairingStats(operator="o", pairing=a, writer_model="w", repair_model="r", n=4, first_try_pass=1, passed=3)
            for a in me.ARMS]
    me.save(rows, "Test CPU", "x.db", 2, (5, 4))
    text = html()
    assert "Not measured yet" not in text and "67% (2/3)" in text and "4 of 5 repair" in text
