"""Orchestration: write -> extract -> safety -> sandbox -> gate, with a repair loop.

    spec -> write N candidates (writer model) -> each: extract -> safety -> sandbox on hidden
            inputs -> gate -> (gate passed) benchmark vs the reference on the largest shape
       some accepted (> 1.0x, CI above 1) : keep the fastest -> status "awaiting_review"
       none, repairs left                 : N repairs of the candidate that got furthest
            it was correct but not faster : a speed round, with the timings fed back
       none, no repairs left              : "rejected" ("rejected_slower" if the best was only slow)

Best-of-N (M16): the N requests of a round go out together, but kernels are checked one at a
time, because two benchmarks at once would spoil each other's timings. The fastest of several
is timed AGAIN and the second result is the one reported: the best of N noisy measurements is
biased upwards (the "winner's curse"), a fresh measurement of the winner is not.

One pass through the gate is one draw of hidden inputs. A kernel that breaks the accuracy rule on
some draws only can pass it by luck, so the kernel to be kept must first pass several more draws
(`recheck`), whose seeds follow from the run's seed so that the result can be reproduced.

Every attempt, failed or not, is written to the SQLite store. The client is anything with
a `chat(role, messages)` method, so the whole loop runs offline with FakeAgnesClient.
"""

from __future__ import annotations

import json
import math
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from agneskernel import memory as repair_memory
from agneskernel import metamorphic
from agneskernel.agnes_client import AgnesReply, ChatClient, LocalModelError, explain_api_error
from agneskernel.bench import BenchResult, run_benchmark
from agneskernel.budget import bounded, remaining, time_budget
from agneskernel.extract import ExtractError, extract_code
from agneskernel.failures import FailureType, how_far
from agneskernel.gate import GateReport, check_case, evaluate
from agneskernel.inputs import Case, generate_cases, new_seed
from agneskernel.oracle import compute_oracle, error_scale
from agneskernel.prompts import repair_messages, timing_details, with_style, write_messages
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


BOUNDS_ELEMENTS = 70_000     # plain Python is slow: 0.5 s for a shape this size, minutes for the largest
BOUNDS_TIMEOUT_S = 20
OUTSIDE_ARRAY = "The kernel uses an index outside an array."     # also how lab.py recognises this failure


def bounds_cases(cases: list[Case]) -> list[Case]:
    """Per dtype: every case of the smallest shape (its edge cases include empty rows), one of the next."""
    out = []
    for dtype in dict.fromkeys(c.dtype for c in cases):
        mine = [c for c in cases if c.dtype == dtype and math.prod(c.shape) <= BOUNDS_ELEMENTS]
        for n, shape in enumerate(sorted({c.shape for c in mine}, key=math.prod)[:2]):
            of_shape = [c for c in mine if c.shape == shape]
            out += of_shape if n == 0 else of_shape[:1]
    return out


def check_bounds(code: str, cases: list[Case]) -> tuple[int, str]:
    """Run the kernel on small inputs as ordinary Python, where NumPy refuses an index outside an array.
    Compiled Numba code does not look: it reads or writes whatever is there, and the answer can still come
    out right. Returns (inputs that ran to the end, error). Only IndexError counts, because Python and
    Numba differ in other ways too; a kernel that cannot run without Numba, or is too slow, gives 0."""
    small = bounds_cases(cases)
    if not small:
        return 0, ""
    with tempfile.TemporaryDirectory(prefix="agneskernel_bounds_") as tmp:
        run = run_in_sandbox(code, small, Path(tmp), timeout_s=int(bounded(BOUNDS_TIMEOUT_S)), jit=False)
    lines = run.error.strip().splitlines()
    if run.ok or run.failure_type != "runtime" or not lines or not lines[-1].startswith("IndexError"):
        return run.ran or 0, ""
    at = next((ln.strip() for ln in reversed(lines[:-1]) if ln.strip(" ~^")), "")      # the offending line of code
    return 0, (f"Failed on case {run.case}:\n{OUTSIDE_ARRAY} Numba does not check this, "
               f"so the compiled kernel silently reads or writes memory it does not own.\n    {at}\n{lines[-1]}")


def evaluate_code(code: str, spec: OperatorSpec, cases: list[Case], timeout_s: int = 60,
                  seed: int = 0, bounds: bool = True) -> CandidateEval:
    """Safety scan, then ONE sandbox run over the hidden cases plus the extra inputs the
    metamorphic relations need, then the gate (ULP vs an oracle where one exists). A kernel that
    passes is also run on small inputs with index checking (`bounds`; the re-checks skip it,
    because indices depend on the shapes, not on the values)."""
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
    if report.passed and bounds:
        report.bounds_checked, outside = check_bounds(code, cases)
        if outside:
            return CandidateEval(passed=False, failure_type="runtime", error=outside)
    if report.passed:
        return CandidateEval(passed=True, gate=report)
    return CandidateEval(passed=False, failure_type="accuracy", error=gate_summary(report), gate=report)


# Re-checks run a few at a time: nothing is being timed, so sharing the cores is fine.
RECHECK_WORKERS = 4
# A batch of re-checks takes 5-12 s here. With less than this left, no further batch starts.
RECHECK_MIN_S = 25.0


class Recheck(BaseModel):
    """Outcome of re-checking an accepted kernel on fresh hidden inputs."""
    asked: int
    passed: int
    failure: CandidateEval | None = None    # the first fresh set it failed, if any

    def describe(self) -> str:
        if self.failure:
            return f"failed on fresh hidden inputs after passing {self.passed} fresh set(s)"
        if self.passed < self.asked:
            return (f"passed {self.passed} of {self.asked} planned fresh sets of hidden inputs; the rest were "
                    "NOT run because the run's time budget was nearly used up")
        return f"passed all {self.asked} fresh sets of hidden inputs"


def recheck(code: str, spec: OperatorSpec, dtypes: list[str], n: int, seed: int, timeout_s: int = 60) -> Recheck:
    """The whole accuracy gate again on `n` fresh input sets (seeds seed, seed+1, ...), stopping
    at the first batch with a failure. Running out of time is reported, never counted as a pass."""
    left = remaining()
    deadline = None if left is None else time.monotonic() + left

    def one(s: int) -> CandidateEval:
        # A new thread does not inherit the run's deadline.
        with time_budget(None if deadline is None else max(deadline - time.monotonic(), 0.1)):
            return evaluate_code(code, spec, generate_cases(spec, s, dtypes), timeout_s=timeout_s, seed=s,
                                 bounds=False)

    passed = 0
    with ThreadPoolExecutor(RECHECK_WORKERS) as pool:
        for start in range(0, n, RECHECK_WORKERS):
            left = remaining()
            if left is not None and left < RECHECK_MIN_S:
                break
            seeds = range(seed + start, seed + min(start + RECHECK_WORKERS, n))
            results = list(pool.map(one, seeds))
            passed += sum(r.passed for r in results)
            bad = [(s, r) for s, r in zip(seeds, results, strict=True) if not r.passed]
            left = remaining()
            if left is not None and left < 1.0:     # cut off by the run's deadline: not the kernel's fault
                bad = [(s, r) for s, r in bad if r.failure_type != "timeout"]
            if bad:
                s, r = bad[0]
                msg = f"Passed the first set of hidden inputs but failed a fresh one (seed {s}). {r.error}"
                return Recheck(asked=n, passed=passed, failure=r.model_copy(update={"error": redact(msg)}))
    return Recheck(asked=n, passed=passed)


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
        msg = f"Verified within tolerance, but its speed cannot be trusted: {bench.suspicious_reason}"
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
    notes: list[str] = []             # things worth knowing that did not stop the run (M16)
    final_eval: CandidateEval | None = None   # evidence for final_code, as reported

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
    candidates: int = 1,
    memory: bool = False,
    on_note: Callable[[str], None] | None = None,
    rechecks: int = 0,
) -> RunResult:
    """Run one full write + repair loop and log it. Never raises on candidate failures;
    an API failure ends the run with status "error" (attempts so far stay logged).

    `benchmark` defaults to the real sandboxed benchmark; tests pass a fake. Pass `run_id`
    to continue a run row created earlier (the server does this to answer immediately).
    `budget_s` (R11) is the whole run's deadline: every step is cut to fit it, and no new
    repair round starts once less than MIN_ROUND_S is left.
    `candidates` is N of best-of-N. `memory` adds similar past repairs to repair prompts and
    remembers this run's repairs. `rechecks` is how many fresh input sets the kernel to be kept
    must also pass. All three default to the plain loop, so experiments change one
    thing at a time; the CLI and the server pass the configured values."""
    start = time.monotonic()
    with time_budget(budget_s):
        result = _run_pipeline(spec, client, store, dtypes, max_repairs, seed, timeout_s, on_attempt,
                               benchmark, run_id, candidates, memory, on_note, rechecks)
    return result.model_copy(update={"elapsed_s": round(time.monotonic() - start, 1)})


# A repair round needs an Agnes reply, a sandbox run and maybe a benchmark: below this many
# seconds it cannot finish inside the budget, so it is better not to start it.
MIN_ROUND_S = 20.0


# Best-of-N: the API calls of a round must leave this long for checking what did arrive, so one
# stuck request cannot use up the whole run.
CHECK_RESERVE_S = 60.0
# Timing the winner again takes a few seconds; with less time than this left it is skipped.
CONFIRM_MIN_S = 30.0


def ask_all(client: ChatClient, role: str, prompts: list[list[dict[str, str]]]) -> list[AgnesReply | Exception]:
    """One reply (or the exception) per prompt, in order. Clients that allow it are called from
    one thread per prompt: waiting for N replies then costs the slowest one, not the sum."""
    out: list[AgnesReply | Exception] = [RuntimeError("no reply")] * len(prompts)
    left = remaining()
    seconds = None if left is None else max(left - CHECK_RESERVE_S, MIN_ROUND_S)

    def ask(i: int) -> None:
        try:
            out[i] = client.chat(role, prompts[i])
        except Exception as e:  # network/auth/rate limit: the other candidates may still arrive
            out[i] = e

    def ask_in_thread(i: int) -> None:
        with time_budget(seconds):      # a new thread does not inherit the run's deadline
            ask(i)

    if len(prompts) == 1 or not getattr(client, "parallel", False):
        for i in range(len(prompts)):
            ask(i)
        return out
    # Daemon threads: Ctrl-C must not wait minutes for replies nobody needs any more.
    threads = [threading.Thread(target=ask_in_thread, args=(i,), daemon=True) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def free_memory(client: ChatClient) -> None:
    """A model on this laptop leaves memory before anything is timed. Agnes runs elsewhere: nothing to do."""
    release = getattr(client, "release", None)
    if release:
        release()


class Checked(BaseModel):
    """One candidate of a round after its checks."""
    attempt_id: int
    record: AttemptRecord
    ev: CandidateEval

    @property
    def rank(self) -> tuple:
        """How good a starting point for the next round: furthest through the checks, then
        fastest (correct but slow) or fewest failed cases (inaccurate)."""
        b, g = self.ev.bench, self.ev.gate
        return (how_far(self.ev.failure_type, g is not None), (b.speedup or 0.0) if b and b.ok else 0.0,
                -len(g.failed) if g else 0)


def _run_pipeline(spec, client, store, dtypes, max_repairs, seed, timeout_s, on_attempt, benchmark, run_id,
                  candidates, memory, on_note, rechecks):
    dtypes = dtypes or list(spec.dtypes)
    seed = new_seed() if seed is None else seed
    benchmark = benchmark or default_benchmark()
    cases = generate_cases(spec, seed, dtypes)  # same hidden cases for every round of this run
    if run_id is None:
        run_id = store.create_run(spec.name, seed, dtypes)
    else:
        store.set_status(run_id, "running")
    attempts: list[AttemptRecord] = []
    notes: list[str] = []
    best: Checked | None = None     # the failed candidate the next round starts from

    def note(text: str) -> None:
        notes.append(redact(text))
        store.add_note(run_id, text)
        if on_note:
            on_note(notes[-1])

    def finish(status: str, error: str | None = None, won: Checked | None = None) -> RunResult:
        final = won or (best if error is None or status != "error" else None)
        store.finish_run(run_id, status, final_attempt_id=final.attempt_id if final else None, error=error)
        if memory:
            try:
                repair_memory.learn(store, run_id)
            except Exception as e:  # remembering is a bonus: it must never lose a finished run
                note(f"The repairs of this run were not remembered: {type(e).__name__}: {e}")
        return RunResult(run_id=run_id, seed=seed, status=status, attempts=attempts, error=error, notes=notes,
                         final_code=won.record.code if won else None, final_eval=won.ev if won else None)

    if getattr(client, "local", False):
        note(f"Written by {client.settings.local_model} on this laptop, not by Agnes.")
    role, kind, messages, shown = "writer", "write", write_messages(spec, dtypes), []
    for rnd in range(max_repairs + 1):
        left = remaining()
        needed = getattr(client, "min_round_s", MIN_ROUND_S)     # a model on this laptop needs longer
        if rnd > 0 and left is not None and left < needed:      # R11: stop instead of overrunning
            return finish(final_status(best.ev if best else None),
                          f"Stopped by the time budget after {rnd} round(s): {max(left, 0):.0f} s were left, "
                          f"too little for another repair round. Nothing was accepted.")
        # A replay asks for exactly as many kernels as the recorded round had.
        n = max(client.round_size(rnd), 1) if hasattr(client, "round_size") else candidates
        prompts = [with_style(messages, i) for i in range(n)]
        replies = ask_all(client, role, prompts)
        errors = [r for r in replies if isinstance(r, Exception)]
        if len(errors) == len(replies):  # exhausted: stop, keep the log
            return finish("error", f"Round {rnd}: {explain_api_error(errors[0])}")
        for i, r in enumerate(replies):
            if isinstance(r, Exception):
                note(f"Round {rnd}, candidate {i + 1} of {n} never arrived: {explain_api_error(r)}")
        try:
            free_memory(client)
        except LocalModelError as e:
            return finish("error", f"Round {rnd}: {e}")

        checked: list[Checked] = []
        seen: dict[str, CandidateEval] = {}     # identical code needs checking only once
        for i, reply in enumerate(replies):
            if isinstance(reply, Exception):
                continue
            code, ev = _check_reply(reply, spec, dtypes, cases, seed, seed + rnd, timeout_s, benchmark, seen,
                                    can_skip=bool(checked))
            record = AttemptRecord(
                round=rnd, model=reply.model, prompt=json.dumps(prompts[i]), response=reply.text,
                code=code, failure_type=ev.failure_type, error=ev.error,
                gate_json=ev.gate.model_dump_json() if ev.gate else None,
                bench_json=ev.bench.model_dump_json() if ev.bench else None,
                prompt_tokens=reply.prompt_tokens, completion_tokens=reply.completion_tokens,
                cost_usd=reply.cost_usd, finish_reason=reply.finish_reason,
                reasoning_tokens=reply.reasoning_tokens,
                retries=reply.retries, retry_wait_s=reply.retry_wait_s,
                candidate=i, base_id=best.attempt_id if best else None, kind=kind,
                memory_json=json.dumps(shown) if shown else None,
            )
            checked.append(Checked(attempt_id=store.add_attempt(run_id, record), record=record, ev=ev))
            attempts.append(record)
            if on_attempt:
                on_attempt(record, ev)

        won = _keep_fastest(checked, spec, dtypes, seed + 1000 + rnd, benchmark, store, note,
                            rechecks=rechecks, recheck_seed=seed + 10_000 + 1000 * rnd, timeout_s=timeout_s)
        if won:
            return finish("awaiting_review", won=won)

        # Next round: repair the candidate that got furthest (the first one on a tie). If it had no
        # code block, show the raw reply instead.
        best = max(checked, key=lambda c: c.rank)
        ev = best.ev
        role, kind = "repair", "speed" if ev.failure_type == "slower" else "repair"
        details = timing_details(ev.bench) if kind == "speed" and ev.bench else ev.error
        past = []
        if memory and rnd < max_repairs:
            past = repair_memory.similar(store, spec.name, ev.failure_type, ev.error, exclude_run=run_id)
        shown = [p.model_dump(include={"id", "run_id", "operator", "failure_type", "outcome", "similarity"})
                 for p in past]
        messages = repair_messages(spec, dtypes, best.record.code or best.record.response, ev.failure_type, details,
                                   memories=repair_memory.as_prompt(past))

    return finish(final_status(best.ev if best else None))


def _check_reply(reply, spec, dtypes, cases, seed, gate_seed, timeout_s, benchmark, seen,
                 can_skip) -> tuple[str | None, CandidateEval]:
    """Extract, gate and (only if verified) benchmark one reply. Returns (code or None, verdict)."""
    try:
        code = extract_code(reply.text)
    except ExtractError as e:
        return None, CandidateEval(passed=False, failure_type="syntax", error=redact(_no_code_reason(reply, e)))
    if code in seen:
        return code, seen[code]
    left = remaining()
    if can_skip and left is not None and left < MIN_ROUND_S:
        return code, CandidateEval(passed=False, failure_type="timeout",
                                   error="Not checked: the run's time budget was nearly used up.")
    ev = evaluate_code(code, spec, cases, timeout_s=timeout_s, seed=gate_seed)
    if ev.passed:  # only gate-verified kernels are ever timed
        ev = apply_benchmark(ev, benchmark(code, spec, dtypes, seed))
    # Kernel stderr is untrusted text: scrub secrets before it is stored or sent to the repair model.
    seen[code] = ev = ev.model_copy(update={"error": redact(ev.error)})
    return code, ev


def _keep_fastest(checked: list[Checked], spec, dtypes, seed, benchmark, store, note, rechecks=0,
                  recheck_seed=0, timeout_s=60) -> Checked | None:
    """The accepted candidate to keep, or None. Fastest first, each must pass the re-check on
    fresh hidden inputs; with several, it is also timed again and must still be faster than the
    reference. Otherwise the next one is tried."""
    accepted = sorted((c for c in checked if c.ev.passed),
                      key=lambda c: -((c.ev.bench.speedup or 0) if c.ev.bench else 0))
    several = len(accepted) > 1

    def update(c: Checked, ev: CandidateEval) -> None:
        c.ev = ev.model_copy(update={"error": redact(ev.error)})
        c.record.failure_type, c.record.error = c.ev.failure_type, c.ev.error
        c.record.gate_json = c.ev.gate.model_dump_json() if c.ev.gate else None
        c.record.bench_json = c.ev.bench.model_dump_json() if c.ev.bench else None
        store.update_check(c.attempt_id, c.ev.failure_type, c.ev.error, c.record.bench_json, c.record.gate_json)

    failed: dict[str, CandidateEval] = {}       # identical code shares its verdict
    for c in accepted:
        who, code = f"Candidate {c.record.candidate + 1}", c.record.code
        if code in failed:
            update(c, failed[code])
            note(f"{who} is the same code as one that just failed. Not accepted.")
            continue
        if rechecks:
            again = recheck(code, spec, dtypes, rechecks, recheck_seed, timeout_s)
            if again.failure:       # its speedup goes too: only verified kernels have one
                failed[code] = again.failure
                update(c, again.failure)
                note(f"{who} passed the gate once, but {again.describe()}. Not accepted.")
                continue
            note(f"{who} {again.describe()}.")
        if not several:
            return c
        # Only kernels that are still verified: never quote the speedup of one that failed.
        ok = [o for o in accepted if o.ev.passed]
        timed = ", ".join(f"candidate {o.record.candidate + 1} {o.ev.bench.speedup:.2f}x" for o in ok)
        left = remaining()
        if left is not None and left < CONFIRM_MIN_S:
            note(f"{len(ok)} kernel(s) passed the gate and were faster ({timed}). Kept {who.lower()}. "
                 "Too little time was left to time it again, so its speedup is the best of several "
                 "measurements and may be slightly high.")
            return c
        first = c.ev.bench.speedup
        update(c, apply_benchmark(c.ev, benchmark(code, spec, dtypes, seed)))
        if c.ev.passed:
            note(f"{len(ok)} kernel(s) passed the gate and were faster ({timed}). {who} was timed again "
                 f"on fresh inputs: {c.ev.bench.speedup:.2f}x (first {first:.2f}x). The second number is reported.")
            return c
        failed[code] = c.ev
        note(f"{who} looked faster once, but not when timed again. Not accepted.")
    return None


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
    rechecks: int = 0,
) -> EditResult:
    """A reviewer's edited kernel goes through exactly the same checks as model code:
    safety scan -> sandbox -> accuracy gate -> benchmark -> re-check on more fresh inputs.
    It uses a FRESH seed, so the edit is tested on hidden inputs nobody has seen. It is
    logged as a new round either way; only a verified, faster edit replaces the run's final
    kernel. A failed edit changes nothing else."""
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
    extra = ""
    if ev.passed and rechecks:
        again = recheck(code, spec, dtypes, rechecks, seed + 10_000, timeout_s)
        extra = f" It {again.describe()}."
        ev = again.failure or ev
    ev = ev.model_copy(update={"error": redact(ev.error)})

    note = (f"Edited by {author or 'a reviewer'} from round {based_on['round'] if based_on else '?'}. "
            f"Checked on fresh hidden inputs (seed {seed}) with the same safety scan, sandbox, "
            "accuracy gate and benchmark as model-written code." + extra)
    record = AttemptRecord(
        round=(max(a["round"] for a in previous) + 1) if previous else 0, model=HUMAN_EDIT, author=author or "",
        prompt=json.dumps([{"role": "user", "content": note}]), response="", code=code,
        failure_type=ev.failure_type, error=ev.error,
        gate_json=ev.gate.model_dump_json() if ev.gate else None,
        bench_json=ev.bench.model_dump_json() if ev.bench else None,
    )
    attempt_id = store.add_attempt(run_id, record)
    if ev.passed and not store.decide(run_id, "awaiting_review", run["final_attempt_id"], new_attempt_id=attempt_id):
        ev = ev.model_copy(update={"passed": False, "error": (
            "The run was already decided, or its kernel replaced, while this edit was being checked. "
            "The edit is logged but not used.")})
    return EditResult(attempt_id=attempt_id, accepted=ev.passed, seed=seed, eval=ev)
