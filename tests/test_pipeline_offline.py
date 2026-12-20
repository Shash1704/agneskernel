"""Offline tests of the full write -> repair loop, using FakeAgnesClient (no network).

The fake replies with scripted model answers, so we can force each failure path and
check the status, the number of attempts, what was logged, and what the repair prompt
would have told the model.
"""

import json

import pytest

from agneskernel.bench import BenchCase, BenchResult, Timing
from agneskernel.fake_client import FakeAgnesClient
from agneskernel.pipeline import run_pipeline
from agneskernel.prompts import repair_messages
from agneskernel.spec import load_spec
from agneskernel.store import Store
from tests.test_sandbox import GOOD_NUMBA, UNSTABLE_NUMBA


def reply(code: str) -> str:
    return f"Here is the kernel:\n```python\n{code}```\n"


def fake_bench(*speedups: float):
    """Benchmark stand-in: returns the given speedups in order (last one repeats), and
    records which code it was asked to time. Real timing is covered in test_bench.py."""
    seq, seen = list(speedups), []

    def bench(code, spec, dtypes, seed):
        seen.append(code)
        s = seq.pop(0) if len(seq) > 1 else seq[0]
        t = Timing(median_ns=1e6, p10_ns=1e6, p90_ns=1e6)
        c = Timing(median_ns=1e6 / s, p10_ns=1e6 / s, p90_ns=1e6 / s)
        case = BenchCase(dtype="float32", shape=[16, 33], baseline=t, candidate=c, speedup=s)
        return BenchResult(ok=True, cases=[case], speedup=s, large_speedup=s > 50, threads=1)
    bench.seen = seen
    return bench


def run(*args, benchmark=None, **kwargs):
    return run_pipeline(*args, benchmark=benchmark or fake_bench(3.0), **kwargs)


# The exact mistake agnes-3.0-flash made in our first live call.
BAD_IMPORT = GOOD_NUMBA.replace("from numba import njit, prange", "from numba import njit, prange, cgutils")


@pytest.fixture
def spec():
    return load_spec("softmax").model_copy(update={"shapes": [[1, 7], [16, 33]]})


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "runs.db")
    yield s
    s.close()


def test_broken_then_fixed_is_awaiting_review(spec, store):
    fake = FakeAgnesClient([reply(BAD_IMPORT), reply(GOOD_NUMBA)])
    result = run(spec, fake, store, seed=1)

    assert result.status == "awaiting_review"
    assert [a.failure_type for a in result.attempts] == ["compile", None]
    assert [role for role, _ in fake.calls] == ["writer", "repair"]
    assert result.attempts[0].model.startswith("fake:")  # simulated output is labelled

    run_row = store.get_run(result.run_id)
    rows = store.attempts(result.run_id)
    assert run_row["status"] == "awaiting_review" and run_row["seed"] == 1
    assert json.loads(run_row["dtypes"]) == ["float32", "float64"]
    assert len(rows) == 2 and run_row["final_attempt_id"] == rows[1]["id"]
    assert rows[0]["failure_type"] == "compile" and "cgutils" in rows[0]["error"]
    assert json.loads(rows[1]["gate_json"])["passed"] is True
    assert result.final_code == GOOD_NUMBA


def test_repair_prompt_carries_failure_but_not_hidden_data(spec, store):
    fake = FakeAgnesClient([reply(UNSTABLE_NUMBA), reply(GOOD_NUMBA)])
    result = run(spec, fake, store, seed=2)
    assert [a.failure_type for a in result.attempts] == ["accuracy", None]

    repair_prompt = fake.calls[1][1][-1]["content"]
    assert "Failure type: accuracy" in repair_prompt
    assert "max_abs=" in repair_prompt and "rel_l2=" in repair_prompt
    assert "worst case:" in repair_prompt and "large_pos" in repair_prompt
    assert UNSTABLE_NUMBA.strip() in repair_prompt          # previous code is shown
    assert "array(" not in repair_prompt                    # no hidden arrays leak
    assert "agneskernel_" not in repair_prompt              # no local sandbox paths


def test_always_broken_is_rejected_after_all_rounds(spec, store):
    fake = FakeAgnesClient([reply(BAD_IMPORT)] * 4)
    result = run(spec, fake, store, max_repairs=3, seed=3)
    assert result.status == "rejected"
    assert len(result.attempts) == 4                         # 1 write + 3 repairs
    assert [a.round for a in result.attempts] == [0, 1, 2, 3]
    assert store.get_run(result.run_id)["status"] == "rejected"


def test_reply_without_code_block_is_syntax_then_repaired(spec, store):
    fake = FakeAgnesClient(["Sorry, I cannot help with that.", reply(GOOD_NUMBA)])
    result = run(spec, fake, store, seed=4)
    assert [a.failure_type for a in result.attempts] == ["syntax", None]
    assert result.attempts[0].code is None
    assert "Sorry, I cannot help" in fake.calls[1][1][-1]["content"]


def test_unsafe_code_is_logged_as_safety_failure(spec, store):
    fake = FakeAgnesClient([reply("import os\n" + GOOD_NUMBA), reply(GOOD_NUMBA)])
    result = run(spec, fake, store, seed=5)
    assert [a.failure_type for a in result.attempts] == ["safety", None]


def test_api_failure_ends_run_with_error_and_keeps_log(spec, store):
    fake = FakeAgnesClient([reply(BAD_IMPORT)])  # runs out on the repair call -> raises
    result = run(spec, fake, store, seed=6)
    assert result.status == "error" and "Round 1" in result.error
    assert len(store.attempts(result.run_id)) == 1
    assert store.get_run(result.run_id)["error"] == result.error


def test_zero_repair_rounds_means_one_attempt(spec, store):
    result = run(spec, FakeAgnesClient([reply(BAD_IMPORT)]), store, max_repairs=0, seed=7)
    assert result.status == "rejected" and len(result.attempts) == 1


def test_repair_error_text_is_truncated(spec):
    msgs = repair_messages(spec, ["float32"], "def kernel(x): pass", "runtime", "x" * 10_000 + "END")
    content = msgs[-1]["content"]
    assert "END" in content and "x" * 2_100 not in content


def test_store_reviews_roundtrip(store):
    run_id = store.create_run("softmax", 1, ["float32"], info={"cpu_count": 1})
    store.add_review(run_id, "approve", "team", "looks good")
    assert store.reviews(run_id)[0]["decision"] == "approve"


def test_reply_cut_off_at_token_limit_is_explained_then_repaired(spec, store):
    # What agnes-2.5-flash did in live run #2: all tokens spent reasoning, empty answer.
    fake = FakeAgnesClient([reply(BAD_IMPORT), "", reply(GOOD_NUMBA)])
    result = run(spec, fake, store, seed=8)
    assert [a.failure_type for a in result.attempts] == ["compile", "syntax", None]
    assert result.status == "awaiting_review"
    assert "output-token limit" in result.attempts[1].error
    assert "Keep your reasoning brief" in fake.calls[2][1][-1]["content"]
    rows = store.attempts(result.run_id)
    assert rows[1]["finish_reason"] == "length" and rows[0]["finish_reason"] == "stop"


def test_old_database_gets_new_columns(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE attempts (id INTEGER PRIMARY KEY, run_id INTEGER, round INTEGER, model TEXT, "
                "prompt TEXT, response TEXT, code TEXT, failure_type TEXT, error TEXT, gate_json TEXT, "
                "bench_json TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL, created_at TEXT)")
    old.commit()
    old.close()
    s = Store(path)
    cols = {r["name"] for r in s.conn.execute("PRAGMA table_info(attempts)")}
    assert {"finish_reason", "reasoning_tokens"} <= cols
    s.close()



def test_bench_result_is_logged_and_only_verified_code_is_timed(spec, store):
    bench = fake_bench(2.5)
    result = run(spec, FakeAgnesClient([reply(UNSTABLE_NUMBA), reply(GOOD_NUMBA)]), store, seed=9, benchmark=bench)
    assert result.status == "awaiting_review"
    assert bench.seen == [GOOD_NUMBA]                 # the accuracy failure was never benchmarked
    rows = store.attempts(result.run_id)
    assert rows[0]["bench_json"] is None
    assert json.loads(rows[1]["bench_json"])["speedup"] == 2.5


def test_slower_kernel_goes_to_repair_then_passes(spec, store):
    fake = FakeAgnesClient([reply(GOOD_NUMBA), reply(GOOD_NUMBA)])
    result = run(spec, fake, store, seed=10, benchmark=fake_bench(0.7, 1.8))
    assert [a.failure_type for a in result.attempts] == ["slower", None]
    prompt = fake.calls[1][1][-1]["content"]
    assert "Failure type: slower" in prompt and "0.70x" in prompt
    assert result.status == "awaiting_review"


def test_always_slower_is_rejected_slower(spec, store):
    result = run(spec, FakeAgnesClient([reply(GOOD_NUMBA)] * 2), store, max_repairs=1, seed=11,
                 benchmark=fake_bench(1.0))           # exactly 1.0x is not faster
    assert result.status == "rejected_slower"
    assert store.get_run(result.run_id)["status"] == "rejected_slower"


def test_continues_existing_run_row(spec, store):
    run_id = store.create_run(spec.name, 12, ["float32"], status="queued")
    result = run(spec, FakeAgnesClient([reply(GOOD_NUMBA)]), store, dtypes=["float32"], seed=12, run_id=run_id)
    assert result.run_id == run_id and store.get_run(run_id)["status"] == "awaiting_review"
    assert len(store.list_runs()) == 1
