"""Orchestration: write -> extract -> safety -> sandbox -> gate, with a repair loop.

    spec -> write (writer model) -> extract -> safety -> sandbox on hidden inputs -> gate
       fail and repairs left: repair (repair model) -> extract -> safety -> ...
       gate passes          : benchmark vs the reference on the largest shape
            faster (> 1.0x)  : status "awaiting_review" (a human approves or rejects)
            not faster       : failure "slower" -> repair, like any other failure
       no repairs left      : status "rejected" ("rejected_slower" if the last one was only slow)

Every attempt, failed or not, is written to the SQLite store. The client is anything with
a `chat(role, messages)` method, so the whole loop runs offline with FakeAgnesClient.
"""

from __future__ import annotations

import json
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from agneskernel import metamorphic
from agneskernel.agnes_client import AgnesReply, ChatClient, explain_api_error
from agneskernel.bench import BenchResult, run_benchmark
from agneskernel.budget import bounded, remaining, time_budget
from agneskernel.extract import ExtractError, extract_code
from agneskernel.failures import FailureType
from agneskernel.gate import GateReport, check_case, evaluate
from agneskernel.inputs import Case, generate_cases, new_seed
from agneskernel.oracle import compute_oracle, error_scale
from agneskernel.prompts import repair_messages, write_messages
from agneskernel.redact import redact
from agneskernel.registry import get_operator
from agneskernel.safety import scan
from agneskernel.sandbox import run_in_sandbox
from agneskernel.spec import OperatorSpec
from agneskernel.store import AttemptRecord, Store


class CandidateEval(BaseModel):
    passed: bool
    failure_type: FailureType | None = None
    error: str = ""
    gate: GateReport | None = None
    bench: BenchResult | None = None


def gate_summary(report: GateReport) -> str:
    """Short text describing how wrong the worst case was (no hidden arrays included)."""
    w = report.worst_case
    if w is None:
        return "no cases evaluated"
    n_fail = len(report.failed)
    head = f"{n_fail}/{len(report.cases)} cases failed" if n_fail else "all cases verified within tolerance"
    detail = f"worst case: {w.name}"
    if w.reason:
        detail += f" ({w.reason})"
    if w.bad_fraction:
        detail += f"; {w.bad_fraction:.1%} of elements wrong"
    if w.max_abs is not None:
        detail += f"; max_abs={w.max_abs:.3e}, rel_l2={w.rel_l2:.3e}"
    if w.worst_index is not None:
        detail += f"; at index {w.worst_index}: got {w.worst_out!r}, expected {w.worst_ref!r}"
    # Which kinds of input break it (names only, e.g. "large_pos[float32]") — never the arrays.
    kinds = sorted({f"{c.name.split('/')[-1]}[{c.name.split('/')[0]}]" for c in report.failed})
    if kinds:
        detail += f". Failing case kinds: {', '.join(kinds)}"
    broken = [f"{n}: {report.metamorphic_notes.get(n, '')}" for n in report.broken_relations]
    if broken:
        head = f"{head}; property check(s) failed" if n_fail else "every case matched, but a property check failed"
        detail += ". Broken properties: " + " | ".join(broken)
    return f"{head}. {detail}"


def evaluate_code(code: str, spec: OperatorSpec, cases: list[Case], timeout_s: int = 60,
                  seed: int = 0) -> CandidateEval:
    """Safety scan, then ONE sandbox run over the hidden cases plus the extra inputs the
    metamorphic relations need, then the gate (ULP vs an oracle where one exists)."""
    safety = scan(code, spec)
    if not safety.ok:
        return CandidateEval(passed=False, failure_type=safety.failure_type, error="\n".join(safety.reasons))

    op = get_operator(spec.name)
    ref_fn = op.module.reference
    extra, rel_runs = metamorphic.plan(op.relations, cases, seed)
    with tempfile.TemporaryDirectory(prefix="agneskernel_") as tmp:
        run = run_in_sandbox(code, cases + extra, Path(tmp), timeout_s=int(bounded(timeout_s)))
        if not run.ok:
            where = f" on case {run.case}" if run.case else ""
            return CandidateEval(passed=False, failure_type=run.failure_type, error=f"Failed{where}:\n{run.error}")
        # Load outputs one at a time so we never hold every array in memory at once.
        results = []
        for i, c in enumerate(cases):
            ref = ref_fn(*c.args)
            results.append(check_case(c.name, run.output(i), ref, spec.tolerance_for(c.dtype),
                                      oracle=compute_oracle(op.module, c.args, ref), k=spec.ulp_k,
                                      scale=error_scale(op.module, c.args), floor=spec.ulp_floor))
        held, notes = _judge_relations(op, spec, cases, extra, rel_runs, run, results)

    report = evaluate(results, held, notes)
    if report.passed:
        return CandidateEval(passed=True, gate=report)
    return CandidateEval(passed=False, failure_type="accuracy", error=gate_summary(report), gate=report)


def _judge_relations(op, spec, cases, extra, rel_runs, run, results) -> tuple[dict[str, bool], dict[str, str]]:
    """Every relation's verdict over all cases it ran on; the first failure is explained."""
    held = {r.name: True for r in op.relations}
    notes = {r.name: r.description for r in op.relations}
    every = cases + extra
    for rr in rel_runs:
        name = rr.relation.name
        if not held[name]:
            continue  # already failed: one explanation is enough
        base = cases[rr.case_index]
        try:
            kernel_outs = [run.output(rr.case_index)] + [run.output(i) for i in rr.extra_index]
            ref_outs = [op.module.reference(*base.args)] + [op.module.reference(*every[i].args) for i in rr.extra_index]
            scales = [error_scale(op.module, a) for a in [base.args] + [every[i].args for i in rr.extra_index]]
            scale = None if scales[0] is None else metamorphic.relation_scale(rr.relation, base.args, scales)
            ok, why = metamorphic.judge(rr, kernel_outs, ref_outs, args=base.args, k=spec.ulp_k,
                                        e_ref=results[rr.case_index].max_ulp_base,
                                        tol=spec.tolerance_for(base.dtype), scale=scale, floor=spec.ulp_floor)
        except Exception as e:  # e.g. the kernel returned a wrong shape on the extra input
            ok, why = False, f"could not be checked: {type(e).__name__}: {e}"
        if not ok:
            held[name] = False
            notes[name] = f"{rr.relation.description}. Broken on {base.name}: {why}"
    return held, notes


def _no_code_reason(reply: AgnesReply, err: ExtractError) -> str:
    """Say WHY there is no code. A reply cut off at the token limit is not a format mistake,
    and the repair model needs a different instruction (think less, answer sooner)."""
    if reply.finish_reason == "length":
        return (
            f"The reply was cut off at the output-token limit ({reply.completion_tokens} tokens, "
            f"{reply.reasoning_tokens} of them spent reasoning) before a complete code block was "
            "written. Keep your reasoning brief and output the full ```python code block."
        )
    return str(err)


Benchmark = Callable[[str, OperatorSpec, list[str], int], BenchResult]


def default_benchmark(threads: int | None = None) -> Benchmark:
    def bench(code: str, spec: OperatorSpec, dtypes: list[str], seed: int) -> BenchResult:
        return run_benchmark(code, spec, dtypes, seed, threads=threads)
    return bench


def apply_benchmark(ev: CandidateEval, bench: BenchResult) -> CandidateEval:
    """Gate passed; decide on speed. Never reports a speedup for a kernel that failed the gate."""
    if not bench.ok:
        msg = f"Verified within tolerance, but the benchmark run failed:\n{bench.error}"
        return ev.model_copy(update={"passed": False, "failure_type": "runtime", "bench": bench, "error": msg})
    if bench.suspicious:
        msg = f"Verified within tolerance, but faster than this machine physically allows: {bench.suspicious_reason}"
        return ev.model_copy(update={"passed": False, "failure_type": "sanity", "bench": bench, "error": msg})
    if bench.speedup is None or bench.speedup <= 1.0:
        msg = f"Verified within tolerance but not faster than {bench.baseline_name}. {bench.describe()}"
        return ev.model_copy(update={"passed": False, "failure_type": "slower", "bench": bench, "error": msg})
    if bench.significant is False:
        lo, hi = bench.speedup_ci95
        msg = (f"Verified within tolerance, but the speedup is not statistically significant: the 95% "
               f"confidence interval {lo:.2f}x-{hi:.2f}x includes 1. {bench.describe()}")
        return ev.model_copy(update={"passed": False, "failure_type": "slower", "bench": bench, "error": msg})
    return ev.model_copy(update={"bench": bench})


def final_status(ev: CandidateEval | None) -> str:
    """Status of a run that ended without an accepted kernel."""
    if ev is None or ev.failure_type != "slower":
        return "rejected"
    b = ev.bench
    return "no_significant_speedup" if b and b.ok and (b.speedup or 0) > 1.0 else "rejected_slower"


class RunResult(BaseModel):
    run_id: int
    seed: int
    status: str                       # awaiting_review | rejected | rejected_slower | no_significant_speedup | error
    attempts: list[AttemptRecord]
    final_code: str | None = None
    error: str | None = None          # set when status == "error"
    elapsed_s: float = 0.0            # wall-clock time of the whole run (R11: under 5 minutes)

    @property
    def total_cost(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def total_tokens(self) -> tuple[int, int]:
        return (sum(a.prompt_tokens for a in self.attempts), sum(a.completion_tokens for a in self.attempts))


def run_pipeline(
    spec: OperatorSpec,
    client: ChatClient,
    store: Store,
    dtypes: list[str] | None = None,
    max_repairs: int = 3,
    seed: int | None = None,
    timeout_s: int = 60,
    on_attempt: Callable[[AttemptRecord, CandidateEval], None] | None = None,
    benchmark: Benchmark | None = None,
    run_id: int | None = None,
    budget_s: float | None = None,
) -> RunResult:
    """Run one full write + repair loop and log it. Never raises on candidate failures;
    an API failure ends the run with status "error" (attempts so far stay logged).

    `benchmark` defaults to the real sandboxed benchmark; tests pass a fake. Pass `run_id`
    to continue a run row created earlier (the server does this to answer immediately).
    `budget_s` (R11) is the whole run's deadline: every step is cut to fit it, and no new
    repair round starts once less than MIN_ROUND_S is left."""
    start = time.monotonic()
    with time_budget(budget_s):
        result = _run_pipeline(spec, client, store, dtypes, max_repairs, seed, timeout_s, on_attempt,
                               benchmark, run_id)
    return result.model_copy(update={"elapsed_s": round(time.monotonic() - start, 1)})


# A repair round needs an Agnes reply, a sandbox run and maybe a benchmark: below this many
# seconds it cannot finish inside the budget, so it is better not to start it.
MIN_ROUND_S = 20.0


def _run_pipeline(spec, client, store, dtypes, max_repairs, seed, timeout_s, on_attempt, benchmark, run_id):
    dtypes = dtypes or list(spec.dtypes)
    seed = new_seed() if seed is None else seed
    benchmark = benchmark or default_benchmark()
    cases = generate_cases(spec, seed, dtypes)  # same hidden cases for every round of this run
    if run_id is None:
        run_id = store.create_run(spec.name, seed, dtypes)
    else:
        store.set_status(run_id, "running")
    attempts: list[AttemptRecord] = []
    # Set by every round; the budget check below only reads them from round 1 on.
    ev: CandidateEval | None = None
    attempt_id: int | None = None

    role, messages = "writer", write_messages(spec, dtypes)
    for rnd in range(max_repairs + 1):
        left = remaining()
        if rnd > 0 and left is not None and left < MIN_ROUND_S:  # R11: stop instead of overrunning
            status = final_status(ev)
            msg = (f"Stopped by the time budget after {rnd} round(s): {max(left, 0):.0f} s were left, "
                   f"too little for another repair round. Nothing was accepted.")
            store.finish_run(run_id, status, final_attempt_id=attempt_id, error=msg)
            return RunResult(run_id=run_id, seed=seed, status=status, attempts=attempts, error=msg)
        try:
            reply = client.chat(role, messages)
        except Exception as e:  # network/auth/rate-limit exhausted: stop, keep the log
            msg = f"Round {rnd}: {explain_api_error(e)}"
            store.finish_run(run_id, "error", error=msg)
            return RunResult(run_id=run_id, seed=seed, status="error", attempts=attempts, error=msg)

        try:
            code: str | None = extract_code(reply.text)
            ev = evaluate_code(code, spec, cases, timeout_s=timeout_s, seed=seed + rnd)
        except ExtractError as e:
            code, ev = None, CandidateEval(passed=False, failure_type="syntax", error=_no_code_reason(reply, e))

        if ev.passed and code is not None:  # only gate-verified kernels are ever timed
            ev = apply_benchmark(ev, benchmark(code, spec, dtypes, seed))
        # Kernel stderr is untrusted text: scrub secrets before it is stored or sent to the repair model.
        ev = ev.model_copy(update={"error": redact(ev.error)})

        record = AttemptRecord(
            round=rnd, model=reply.model, prompt=json.dumps(messages), response=reply.text,
            code=code, failure_type=ev.failure_type, error=ev.error,
            gate_json=ev.gate.model_dump_json() if ev.gate else None,
            bench_json=ev.bench.model_dump_json() if ev.bench else None,
            prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
            cost_usd=reply.cost_usd, finish_reason=reply.finish_reason,
            reasoning_tokens=reply.reasoning_tokens,
            retries=reply.retries, retry_wait_s=reply.retry_wait_s,
        )
        attempt_id = store.add_attempt(run_id, record)
        attempts.append(record)
        if on_attempt:
            on_attempt(record, ev)

        if ev.passed:
            store.finish_run(run_id, "awaiting_review", final_attempt_id=attempt_id)
            return RunResult(run_id=run_id, seed=seed, status="awaiting_review",
                             attempts=attempts, final_code=code)

        # Next round is a repair. If there was no code block, show the raw reply instead.
        role = "repair"
        messages = repair_messages(spec, dtypes, code or reply.text, ev.failure_type, ev.error)

    status = final_status(ev)
    store.finish_run(run_id, status, final_attempt_id=attempt_id)
    return RunResult(run_id=run_id, seed=seed, status=status, attempts=attempts)


# --- human edit before approval ---------------------------------------------------------

HUMAN_EDIT = "human edit"   # the "model" name stored on attempts a reviewer wrote


class EditResult(BaseModel):
    attempt_id: int
    accepted: bool             # True: the edit is now the kernel that approval applies to
    seed: int
    eval: CandidateEval


def check_human_edit(
    spec: OperatorSpec,
    store: Store,
    run_id: int,
    code: str,
    benchmark: Benchmark | None = None,
    timeout_s: int = 60,
    seed: int | None = None,
    author: str | None = None,
) -> EditResult:
    """A reviewer's edited kernel goes through exactly the same checks as model code:
    safety scan -> sandbox -> accuracy gate -> benchmark. It uses a FRESH seed, so the edit is
    tested on hidden inputs nobody has seen. It is logged as a new round either way; only a
    verified, faster edit replaces the run's final kernel. A failed edit changes nothing else."""
    run = store.get_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    dtypes = json.loads(run["dtypes"])
    seed = new_seed() if seed is None else seed
    benchmark = benchmark or default_benchmark()
    previous = store.attempts(run_id)
    based_on = next((a for a in previous if a["id"] == run["final_attempt_id"]), None)

    ev = evaluate_code(code, spec, generate_cases(spec, seed, dtypes), timeout_s=timeout_s, seed=seed)
    if ev.passed:  # only gate-verified kernels are ever timed
        ev = apply_benchmark(ev, benchmark(code, spec, dtypes, seed))
    ev = ev.model_copy(update={"error": redact(ev.error)})

    note = (f"Edited by {author or 'a reviewer'} from round {based_on['round'] if based_on else '?'}. "
            f"Checked on fresh hidden inputs (seed {seed}) with the same safety scan, sandbox, "
            "accuracy gate and benchmark as model-written code.")
    record = AttemptRecord(
        round=(max(a["round"] for a in previous) + 1) if previous else 0, model=HUMAN_EDIT, author=author or "",
        prompt=json.dumps([{"role": "user", "content": note}]), response="", code=code,
        failure_type=ev.failure_type, error=ev.error,
        gate_json=ev.gate.model_dump_json() if ev.gate else None,
        bench_json=ev.bench.model_dump_json() if ev.bench else None,
    )
    attempt_id = store.add_attempt(run_id, record)
    if ev.passed:
        store.finish_run(run_id, "awaiting_review", final_attempt_id=attempt_id)
    return EditResult(attempt_id=attempt_id, accepted=ev.passed, seed=seed, eval=ev)
