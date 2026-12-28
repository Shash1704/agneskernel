"""Command-line entry point.

    python -m agneskernel.cli run softmax [--dtype float32] [--rounds 3] [--show-code]
    python -m agneskernel.cli run softmax --code-file my_kernel.py   # check a local kernel, no API
    python -m agneskernel.cli runs                                     # list saved runs
    python -m agneskernel.cli replay 10            # or: replay demo/run_10.json (offline)
    python -m agneskernel.cli export 10            # -> demo/run_10.json
    python -m agneskernel.cli board                # results board (also at /board)
    python -m agneskernel.cli savings --bill 1000000 --share 0.2 --speedup 1.5
    python -m agneskernel.cli sizes                # from what array size on is each approved kernel faster?
    python -m agneskernel.cli compare-models -n 3  # 3.0+2.5 vs 3.0+3.0 (real API calls)

`run` does write -> safety -> sandbox -> gate -> benchmark, then up to --rounds repair
rounds, logging every attempt to SQLite. Speedup is shown only for gate-verified kernels.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table

from agneskernel.agnes_client import AgnesClient, AgnesConfigError, LocalModelError
from agneskernel.bench import BenchResult, run_benchmark
from agneskernel.config import PACKAGE_DIR, Settings, get_settings
from agneskernel.energy import NOT_MEASURED
from agneskernel.fake_client import ReplayClient
from agneskernel.gate import GateReport, coverage_lines
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.local_client import MARK, LocalClient
from agneskernel.pipeline import (
    HUMAN_EDIT,
    CandidateEval,
    apply_benchmark,
    default_benchmark,
    evaluate_code,
    gate_summary,
    run_pipeline,
)
from agneskernel.sandbox import isolation
from agneskernel.spec import load_spec
from agneskernel.store import AttemptRecord, Store, load_export

console = Console()
COLUMNS = ("round", "model", "result", "max-abs", "rel-L2", "speedup", "tokens in/out", "cost $")


def _new_attempt_table(title: str) -> Table:
    t = Table(title=title)
    for col in COLUMNS:
        t.add_column(col, no_wrap=True)
    return t


def _row(a: AttemptRecord, ev: CandidateEval) -> list[str]:
    w = ev.gate.worst_case if ev.gate else None
    # "verified" = verified within tolerance on the test suite (full wording in the summary line)
    result = "[green]verified[/]" if ev.passed else f"[red]{ev.failure_type}[/]"
    return [
        # "+2 retries": Agnes answered 429/503 and we backed off before this reply (R10).
        str(a.round),
        a.model + (f" [yellow]+{a.retries} retr{'y' if a.retries == 1 else 'ies'}[/]" if a.retries else ""),
        result,
        f"{w.max_abs:.2e}" if w and w.max_abs is not None else "-",
        f"{w.rel_l2:.2e}" if w and w.rel_l2 is not None else "-",
        _speedup_cell(ev.bench),
        f"{a.prompt_tokens}/{a.completion_tokens}",
        f"{a.cost_usd:.6f}",
    ]


def _speedup_cell(b: BenchResult | None) -> str:
    # No benchmark => no speedup. Benchmarks only run on gate-verified kernels.
    if b is None or not b.ok or b.speedup is None:
        return "-"
    colour = "green" if b.speedup > 1.0 and b.significant is not False and not b.suspicious else "red"
    flag = " [red]impossible[/]" if b.suspicious else (" [yellow]![/]" if b.large_speedup else "")
    if b.significant is False and not b.suspicious:
        flag += " [yellow](CI includes 1)[/]"
    return f"[{colour}]{b.speedup:.2f}x[/]{flag}"


def _bench_table(b: BenchResult) -> Table:
    pin = "pinned" if b.pinned else "NOT pinned (Linux only)"
    t = Table(title=f"Benchmark vs {b.baseline_name}: {b.threads} threads, {pin}, "
                    f"{b.warmup} warm-up + {b.repeats} timed runs, interleaved")
    single = b.per_dtype_single()
    cols = ["dtype", "shape", f"{b.baseline_name} median ms (p10-p90)", "kernel median ms (p10-p90)", "speedup"]
    if single:
        cols.append("speedup, 1 thread")
    stats = any(c.speedup_ci95 for c in b.cases)
    if stats:
        cols += ["95% CI", "p", "% roofline (ref)"]
    for col in cols:
        t.add_column(col, no_wrap=True)
    ms = lambda ns: f"{ns / 1e6:.3f}"
    for c in b.cases:
        row = [c.dtype, "x".join(map(str, c.shape)),
               f"{ms(c.baseline.median_ns)} ({ms(c.baseline.p10_ns)}-{ms(c.baseline.p90_ns)})",
               f"{ms(c.candidate.median_ns)} ({ms(c.candidate.p10_ns)}-{ms(c.candidate.p90_ns)})",
               f"{c.speedup:.2f}x"]
        if single:
            s = single.get(c.dtype)
            row.append("-" if s is None else f"[{'green' if s > 1 else 'red'}]{s:.2f}x[/]")
        if stats:
            ci = c.speedup_ci95
            row.append(f"[{'green' if c.significant else 'red'}]{ci[0]:.2f}-{ci[1]:.2f}x[/]" if ci else "-")
            row.append(f"{c.mann_whitney_p:.1e}" if c.mann_whitney_p is not None else "-")
            k, r = c.candidate_roof, c.baseline_roof
            row.append(f"{k.pct_of_roofline:.0f}% ({r.pct_of_roofline:.0f}%)" if k and r else "-")
        t.add_row(*row)
    return t


def _print_bench(b: BenchResult | None) -> None:
    if b is None or not b.ok:
        return
    console.print(_bench_table(b))
    if b.per_dtype_single():
        console.print("[dim]Decision uses the configured threads; the 1-thread column shows how much "
                      "of the speedup is better code rather than more cores (the reference uses one core).[/]")
    if b.speedup_ci95:
        saved = f"{b.energy_saving_pct:.0f}% saved" if b.energy_saving_pct is not None else NOT_MEASURED
        console.print(f"[dim]95% CI: paired bootstrap over {b.repeats} interleaved pairs; accepted only if above 1x "
                      f"for every dtype. Roofline measured on {b.machine or 'this machine'}; energy: {saved}.[/]")
    if b.suspicious:
        console.print(f"[red]Sanity check failed, do not trust this speed:[/] {escape(b.suspicious_reason or '')}")
    elif b.large_speedup:
        console.print("[yellow]Speedup above 50x: inspect the kernel by hand before approving.[/]")


def _case_table(report: GateReport) -> Table:
    """Pass counts per case kind and dtype, so you can see *which* edge cases break."""
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    ratio: dict[tuple[str, str], float] = {}
    for c in report.cases:
        dtype, _, kind = c.name.split("/")
        counts[(kind, dtype)][0] += c.passed
        counts[(kind, dtype)][1] += 1
        if c.ulp_ratio is not None:
            ratio[(kind, dtype)] = max(ratio.get((kind, dtype), 0.0), c.ulp_ratio)
    dtypes = sorted({d for _, d in counts})
    t = Table(title="Accuracy gate per case kind (passed/total, worst ULP error / reference's)")
    t.add_column("case kind")
    for d in dtypes:
        t.add_column(d)
    for kind in dict.fromkeys(k for k, _ in counts):
        cells = []
        for d in dtypes:
            p, n = counts.get((kind, d), [0, 0])
            r = ratio.get((kind, d))
            cells.append(f"[{'green' if p == n else 'red'}]{p}/{n}[/]" + (f" {r:.2f}x" if r is not None else ""))
        t.add_row(kind, *cells)
    return t


def _short_error(ev: CandidateEval, lines: int = 6) -> str:
    """Last few lines of the error: enough to read on screen, the full text is in the DB."""
    tail = [ln for ln in ev.error.strip().splitlines() if ln.strip()][-lines:]
    return "\n".join(tail)


def _header(spec_name: str, dtypes: list[str], seed: int | str) -> None:
    console.print(f"[bold]AgnesKernel[/] operator={spec_name} dtypes={dtypes} seed={seed} "
                  f"machine={platform.machine()} {platform.system()} py{platform.python_version()}")


def cmd_run_local(args: argparse.Namespace) -> int:
    """Check a hand-written kernel file: no API call, nothing stored."""
    spec = load_spec(args.operator)
    dtypes = args.dtype or list(spec.dtypes)
    seed = new_seed()
    _header(spec.name, dtypes, seed)
    code = Path(args.code_file).read_text()
    if args.show_code:
        console.print(Syntax(code, "python", line_numbers=True))
    ev = evaluate_code(code, spec, generate_cases(spec, seed, dtypes), get_settings().sandbox_timeout_s, seed=seed)
    if ev.passed:
        console.print(f"Verified within tolerance; benchmarking against {spec.baseline}...")
        ev = apply_benchmark(ev, run_benchmark(code, spec, dtypes, seed, threads=_threads(args)))
    a = AttemptRecord(round=0, model="local file", prompt="", response="", code=code,
                      failure_type=ev.failure_type, error=ev.error)
    t = _new_attempt_table("Local kernel (no API call)")
    t.add_row(*_row(a, ev))
    console.print(t)
    if ev.gate:
        console.print(_case_table(ev.gate))
        console.print(gate_summary(ev.gate))
        for line in coverage_lines(ev.gate):
            console.print(f"[dim]{line}[/]")
    _print_bench(ev.bench)
    if not ev.passed and ev.failure_type != "accuracy":
        console.print(f"[red]{ev.failure_type} failure:[/]\n{escape(_short_error(ev, 15))}")
    return 0 if ev.passed else 1


def _with_max_rpm(settings: Settings, args: argparse.Namespace) -> Settings:
    if args.max_rpm is None:
        return settings
    if args.max_rpm < 0:
        raise ValueError("--max-rpm must be 0 (no limit) or a positive number.")
    return dataclasses.replace(settings, max_rpm=args.max_rpm)


def _threads(args: argparse.Namespace) -> int:
    return args.threads or get_settings().bench_threads


def _drive(spec, client, store: Store, dtypes: list[str], rounds: int, seed: int,
           args: argparse.Namespace, run_id: int, repair_model: str, candidates: int = 1, memory: bool = False):
    """Run the pipeline and print each attempt as it finishes; returns the RunResult."""
    settings = get_settings()
    summary = _new_attempt_table("Attempts")
    last_gate: list[GateReport] = []
    last_bench: list[BenchResult] = []

    def on_attempt(a: AttemptRecord, ev: CandidateEval) -> None:
        row = _row(a, ev)
        summary.add_row(*row)
        name = f"Attempt {a.round}" + (f", candidate {a.candidate + 1}" if candidates > 1 else "")
        t = _new_attempt_table(f"{name} ({a.kind})")
        t.add_row(*row)
        console.print(t)
        if getattr(args, "show_code", False) and a.code:
            console.print(Syntax(a.code, "python", line_numbers=True))
        if ev.gate:
            last_gate[:] = [ev.gate]
        if ev.bench:
            last_bench[:] = [ev.bench]
            _print_bench(ev.bench)
        if not ev.passed:
            console.print(f"[red]{ev.failure_type}:[/] {escape(_short_error(ev))}\n")
            if a.round < rounds and candidates == 1:
                console.print(f"Sending the failure to {repair_model} for repair...")

    result = run_pipeline(spec, client, store, dtypes, max_repairs=rounds, seed=seed,
                          timeout_s=settings.sandbox_timeout_s, on_attempt=on_attempt,
                          benchmark=default_benchmark(_threads(args)), run_id=run_id,
                          budget_s=settings.run_budget_s or None, candidates=candidates, memory=memory,
                          on_note=lambda text: console.print(f"[cyan]{escape(text)}[/]"),
                          rechecks=settings.rechecks)
    if result.final_eval:       # with several candidates, the kept one need not be the last one
        last_gate[:] = [result.final_eval.gate] if result.final_eval.gate else []
        last_bench[:] = [result.final_eval.bench] if result.final_eval.bench else []

    console.rule("Run summary")
    console.print(summary)
    if last_gate:
        console.print(_case_table(last_gate[0]))
        console.print(gate_summary(last_gate[0]))
        for line in coverage_lines(last_gate[0]):
            console.print(f"[dim]{line}[/]")
    if last_bench and result.status == "awaiting_review":
        console.print(f"Benchmark: {last_bench[0].describe()}")
    return result


def _print_status(result, label: str) -> None:
    p_tok, c_tok = result.total_tokens
    colour = {"awaiting_review": "green"}.get(result.status, "red")
    console.print(f"{label}: status [{colour}]{result.status}[/] after {len(result.attempts)} "
                  f"attempt(s) in {result.elapsed_s:.0f} s; tokens {p_tok}+{c_tok}; cost ${result.total_cost:.6f}")
    if result.error:
        console.print(f"[red]{escape(result.error)}[/]")


def cmd_run(args: argparse.Namespace) -> int:
    if args.code_file:
        return cmd_run_local(args)

    settings = _with_max_rpm(get_settings(), args)
    if args.candidates is not None and not 1 <= args.candidates <= 8:
        raise ValueError("--candidates must be between 1 and 8.")
    spec = load_spec(args.operator)
    dtypes = args.dtype or list(spec.dtypes)
    rounds = settings.max_repair_rounds if args.rounds is None else args.rounds
    try:
        if args.local:      # the emergency backup: a small model on this laptop
            client = LocalClient(settings)
            client.check()
            settings = dataclasses.replace(settings, writer_model=settings.local_model + MARK,
                               repair_model=settings.local_model + MARK)
        else:
            client = AgnesClient(settings)
    except (AgnesConfigError, LocalModelError) as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 2

    with closing(Store(settings.db_path)) as store:
        seed = new_seed()
        # Create the run row here (not inside the pipeline) so Ctrl-C can close it properly.
        run_id = store.create_run(spec.name, seed, dtypes)
        _header(spec.name, dtypes, seed)
        console.print(f"Run #{run_id}. Writer: {settings.writer_model}, repair: {settings.repair_model}, "
                      f"up to {rounds} repair round(s). Logging to {settings.db_path}")
        n = settings.candidates if args.candidates is None else args.candidates
        use_memory = settings.memory and not args.no_memory
        console.print(f"Asking {settings.writer_model} for {n} Numba kernel(s) per round"
                      f"{', with repair memory' if use_memory else ''}...")
        try:
            result = _drive(spec, client, store, dtypes, rounds, seed, args, run_id, settings.repair_model,
                            n, use_memory)
        except KeyboardInterrupt:
            store.finish_run(run_id, "error", error="Interrupted by the user (Ctrl-C).")
            console.print(f"\n[yellow]Stopped. Run #{run_id} is saved as 'error' with the attempts so far.[/]")
            return 130
        _print_status(result, f"Run [bold]#{run_id}[/]")
        console.print(f"[dim]Kernels ran in: {isolation()}[/]")
        console.print(f"Review it in the browser: /runs/{run_id}/page (start the server with "
                      "`.venv/bin/uvicorn agneskernel.server:app`)")
    return 0 if result.status == "awaiting_review" else 1


def _load_recorded(source: str) -> dict:
    """A run id from the local DB, or a path to an exported .json file."""
    if source.isdigit():
        with closing(Store(get_settings().db_path)) as store:
            data = store.export_run(int(source))
        if data is None:
            raise LookupError(f"Run #{source} is not in {get_settings().db_path}. "
                              "Use `python -m agneskernel.cli runs` to list saved runs, "
                              "or pass an exported .json file.")
        return data
    if not Path(source).exists():
        raise LookupError(f"'{source}' is neither a run id nor an existing file.")
    return load_export(source)


def cmd_replay(args: argparse.Namespace) -> int:
    """Re-run a saved run offline: recorded model replies, live safety/sandbox/gate/bench."""
    data = _load_recorded(args.source)
    run = data["run"]
    recorded = [a for a in data["attempts"] if a["model"] != HUMAN_EDIT]   # edits are not model replies
    if not recorded:
        console.print(f"[red]Run #{run['id']} has no recorded attempts to replay.[/]")
        return 1
    spec = load_spec(run["operator"])
    dtypes = json.loads(run["dtypes"])
    console.print(f"[bold yellow]REPLAY of run #{run['id']}[/] ({run['created_at']} UTC, recorded status "
                  f"'{run['status']}'). No API calls: the model replies are the recorded ones, and every "
                  "check (safety, sandbox, accuracy gate, benchmark) runs again live on this machine. "
                  "Tokens and cost shown are from the original run.")
    _header(spec.name, dtypes, run["seed"])

    # In-memory store: a replay is a demonstration, not a new run in the log.
    with closing(Store(":memory:")) as store:
        run_id = store.create_run(spec.name, run["seed"], dtypes)
        result = _drive(spec, ReplayClient(recorded), store, dtypes, max(a["round"] for a in recorded),
                        run["seed"], args, run_id, "the recorded repair reply",
                        candidates=max(a.get("candidate") or 0 for a in recorded) + 1)
    _print_status(result, "Replay")

    then = [a["failure_type"] or "verified" for a in recorded]
    now = [a.failure_type or "verified" for a in result.attempts]
    if then == now:
        console.print(f"[green]Replay matches the recorded run:[/] {' -> '.join(now)}")
    elif [x == "verified" for x in then] == [x == "verified" for x in now]:
        moved = [f"attempt {i}: {a}, now {b}" for i, (a, b) in enumerate(zip(then, now, strict=True), 1) if a != b]
        console.print(f"[green]Same decisions as the recorded run:[/] {' -> '.join(now)}. The checks have changed "
                      f"since the recording, so some kernels fail at a different one ({'; '.join(moved)}).")
    else:
        console.print(f"[yellow]Replay differs from the recorded run.[/] Recorded: {' -> '.join(then)}; "
                      f"replayed: {' -> '.join(now)}. (Code changes since the recording, e.g. a more "
                      "lenient code extractor, or timing noise near 1.0x, can cause this.)")
    return 0 if result.status == "awaiting_review" else 1


def cmd_export(args: argparse.Namespace) -> int:
    with closing(Store(get_settings().db_path)) as store:
        data = store.export_run(args.run_id)
    if data is None:
        raise LookupError(f"Run #{args.run_id} is not in {get_settings().db_path}.")
    out = Path(args.output or f"demo/run_{args.run_id}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1))
    console.print(f"Exported run #{args.run_id} ({len(data['attempts'])} attempts) to {out}. "
                  f"Replay it anywhere with: python -m agneskernel.cli replay {out}")
    return 0


def cmd_snapshot(args: argparse.Namespace) -> int:
    from agneskernel.snapshot import build_snapshot  # imports the web stack only when needed

    pages = build_snapshot([Path(e) for e in args.exports], Path(args.output))
    console.print(f"Wrote a read-only snapshot ({len(pages)} pages) to {args.output}/. "
                  f"Open {args.output}/index.html, or publish the folder with GitHub Pages.")
    return 0


def cmd_demo_db(args: argparse.Namespace) -> int:
    from agneskernel.demo import build_demo_db

    ids = build_demo_db([Path(e) for e in args.exports], Path(args.output))
    console.print(f"Wrote {args.output} with run(s) {', '.join(map(str, ids))}.")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from agneskernel.demo import serve

    console.print(f"Demo on copies in .demo/ (the real runs and approved kernels cannot change): "
                  f"http://127.0.0.1:{args.port}   Ctrl+C stops it.")
    serve(args.port)
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    store = Store(get_settings().db_path)
    t = Table(title="Saved runs")
    for col in ("id", "operator", "created (UTC)", "status", "attempts", "seed"):
        t.add_column(col)
    for r in store.list_runs():
        t.add_row(str(r["id"]), r["operator"], r["created_at"], r["status"],
                  str(len(store.attempts(r["id"]))), str(r["seed"]))
    console.print(t)
    store.close()
    return 0


def cmd_keygen(args: argparse.Namespace) -> int:
    from agneskernel.certify import CertifyError, _load_public, key_id, keygen

    try:
        priv, pub = keygen(force=args.force)
    except CertifyError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 1
    console.print(f"Signing key: {priv} (private: never commit or share it; it is gitignored).\n"
                  f"Public key:  {pub} (commit this one: CI uses it to check certificates).\n"
                  f"Key id: {key_id(_load_public(pub))}")
    return 0


def cmd_certify(args: argparse.Namespace) -> int:
    from agneskernel.certify import CertifyError, certify_run
    from agneskernel.server import replacement, run_detail

    with closing(Store(get_settings().db_path)) as store:
        run = run_detail(store, args.run_id) if store.get_run(args.run_id) else None
        old = replacement(run) if run and run["status"] == "approved" else None
        if old and not args.replace:      # the web page asks the same question before an approval
            for r in old["rows"]:
                speed = f", {r['old_speedup']:.2f}x" if r["old_speedup"] else ""
                console.print(f"[yellow]{old['operator']}/{r['dtype']}[/] already has an approved kernel "
                              f"(run {r['old_run'] or '?'}{speed}, approved by {r['approver'] or '?'}).")
            console.print(f"Nothing was changed. To replace it with run {args.run_id}, add --replace.")
            return 1
        try:
            folders = certify_run(store, args.run_id, approver=args.approver, reverify=args.reverify)
        except CertifyError as e:
            console.print(f"[red]Not certified:[/] {escape(str(e))}")
            return 1
    for f in folders:
        console.print(f"[green]Signed[/] {f}")
    return 0


def cmd_verify_cert(args: argparse.Namespace) -> int:
    from agneskernel.certify import approved_folders, verify_dir

    folders = [Path(p) for p in args.paths] or approved_folders()
    if not folders:
        console.print("No approved kernels to check.")
        return 0
    bad = 0
    for folder in folders:
        c = verify_dir(folder)
        bad += not c.ok
        console.print(f"[{'green' if c.ok else 'red'}]{'valid' if c.ok else 'INVALID'}[/] {folder}"
                      + ("" if c.ok else ": " + escape("; ".join(c.problems))))
    return 1 if bad else 0


def _verdict_table(title: str, verdicts) -> Table:
    t = Table(title=title)
    for col in ("kernel", "result", "speed", "problem"):
        t.add_column(col, overflow="fold")
    for v in verdicts:
        t.add_row(v.name, "[green]pass[/]" if v.ok else f"[red]FAIL ({v.stage})[/]", v.speed,
                  escape("; ".join(v.problems)))
    return t


def cmd_verify(args: argparse.Namespace) -> int:
    from agneskernel.verify import verify_approved

    verdicts = verify_approved(bench=not args.no_bench, margin=args.margin)
    if not verdicts:
        console.print("No approved kernels in kernels/approved/: nothing to verify.")
        return 0
    console.print(_verdict_table("Approved kernels: certificate, accuracy gate on fresh inputs"
                                 + ("" if args.no_bench else ", benchmark"), verdicts))
    failed = [v for v in verdicts if not v.ok]
    console.print(f"{len(verdicts) - len(failed)}/{len(verdicts)} approved kernels verified within tolerance"
                  + ("" if args.no_bench else " and still faster") + ".")
    return 1 if failed else 0


def cmd_sizes(args: argparse.Namespace) -> int:
    from agneskernel.sizes import measure_all, sizes_path

    done = measure_all(lambda line: console.print(line, highlight=False))
    console.print(f"Measured {len(done.kernels)} kernels on {done.machine}. "
                  f"Saved for the results board: {sizes_path().name} (shown at /board)")
    return 0 if done.kernels else 1


def cmd_lab_record(args: argparse.Namespace) -> int:
    from agneskernel import lab

    settings = get_settings()
    done = lab.record(default_benchmark(settings.bench_threads), settings.sandbox_timeout_s,
                      lambda line: console.print(line, highlight=False))
    console.print(f"Recorded {len(done['verdicts'])} checks on {done['machine']} for the public \"Break it\" page: "
                  f"{lab.record_path().name}. Rebuild the site with `cli snapshot`.")
    return 0


def cmd_verify_external(args: argparse.Namespace) -> int:
    from agneskernel.verify import verify_external

    verdicts = verify_external(bench=not args.no_bench)
    if not verdicts:
        console.print("No kernels in kernels/external/.")
        return 0
    console.print(_verdict_table("External kernels (written outside Agnes): same gate and benchmark", verdicts))
    from agneskernel.results import save_external
    from agneskernel.roofline import machine_name

    path = save_external(verdicts, machine_name())
    console.print(f"Saved for the results board: {path.name} (shown at /board)")
    return 1 if any(not v.ok for v in verdicts) else 0


def cmd_worker(args: argparse.Namespace) -> int:
    """Join a verification fleet: check approved kernels on this machine for a coordinator."""
    from agneskernel.fleet.coordinator import fleet_token
    from agneskernel.fleet.worker import Client, ServerRefused, check_platform, run_worker, worker_info

    check_platform()
    token = args.token or fleet_token(create=False)
    if not token:
        raise ValueError("No fleet token. On the coordinator, run `python -m agneskernel.cli fleet-token` and pass "
                         "it here with --token (or set AGNES_FLEET_TOKEN).")
    try:
        n = run_worker(Client(args.server, token), worker_info(args.name), bench=not args.no_bench, once=args.once,
                       say=lambda text: console.print(escape(text)))
    except ServerRefused as e:
        console.print(f"[red]The server refused this worker:[/] {escape(e.detail)}")
        return 1
    console.print(f"{n} job(s) answered.")
    return 0


def cmd_fleet_run(args: argparse.Namespace) -> int:
    """The offline worker: check every approved kernel here and save a file for the /fleet page."""
    from agneskernel.fleet.worker import check_platform, run_offline, worker_info

    check_platform()
    data = run_offline(worker_info(args.name), bench=not args.no_bench, say=lambda text: console.print(escape(text)))
    if not data.results:
        console.print("No signed kernels in kernels/approved/: nothing to check.")
        return 0
    Path(args.out).write_text(data.model_dump_json(indent=1) + "\n")
    console.print(f"Saved {len(data.results)} result(s) to {escape(args.out)}. "
                  "Upload it on the coordinator's /fleet page.")
    return 1 if any(r.status in ("failed", "refused", "error") for r in data.results) else 0


def cmd_fleet_token(args: argparse.Namespace) -> int:
    from agneskernel.fleet.coordinator import fleet_token, lan_ip

    token, ip = fleet_token(), lan_ip()
    console.print("1. On this laptop, serve on the network (other machines can only read, or join as workers):")
    print("   .venv/bin/uvicorn agneskernel.server:app --host 0.0.0.0 --port 8000")
    console.print("2. On each teammate's laptop, in an up-to-date checkout:")
    server = f"http://{ip or '<this-laptop-ip>'}:8000"
    print(f"   .venv/bin/python -m agneskernel.cli worker --server {server} --token={token}")   # print: never wrapped
    console.print("[dim]The token is a shared password sent over plain HTTP: use a network you trust.[/]")
    return 0


def cmd_board(args: argparse.Namespace) -> int:
    """The results board in the terminal: the same rows as /board."""
    from agneskernel.results import load_external

    with closing(Store(get_settings().db_path)) as store:
        rows = store.latest_results() + load_external()
    if not rows:
        console.print("No finished runs yet.")
        return 0
    t = Table(title="Results board: approved (else newest) result per operator x dtype x source")
    for col in ("operator", "dtype", "source", "speedup", "95% CI", "ULP kernel/NumPy", "rounds", "cost $", "status"):
        t.add_column(col, justify="right" if col in ("speedup", "95% CI", "rounds", "cost $") else "left",
                     no_wrap=col in ("operator", "dtype", "speedup"))
    notes: dict[str, int] = {}   # each distinct note gets a number, printed under the table
    for r in sorted(rows, key=lambda r: (r.operator, r.dtype, r.source)):
        ci = f"{r.speedup_ci95[0]:.2f}-{r.speedup_ci95[1]:.2f}" if r.speedup_ci95 else "-"
        has_ulp = r.max_ulp_cand is not None and r.max_ulp_base is not None
        ulp = f"{r.max_ulp_cand:.1f}/{r.max_ulp_base:.1f}" if has_ulp else "-"
        mark = f" [{notes.setdefault(r.note, len(notes) + 1)}]" if r.note else ""
        t.add_row(r.operator, r.dtype, r.source + (f" #{r.run_id}" if r.run_id else ""),
                  f"[green]{r.speedup:.2f}x[/]" if r.speedup else "-", ci, ulp,
                  str(r.repair_rounds) + ("*" if r.first_try_pass else ""),
                  f"{r.cost_usd:.5f}" if r.source == "agnes" else "-",
                  escape(r.status.replace("_", " ") + mark))
    console.print(t)
    console.print("[dim]rounds: repair rounds used; * = accepted on the first try.[/]")
    for note, i in notes.items():
        console.print(escape(f"[{i}] {note}"))
    console.print("[dim]A speedup is shown only if the kernel passed the gate and the sanity check and its "
                  "95% CI is above 1x, in the same run.[/]")
    return 0


def cmd_savings(args: argparse.Namespace) -> int:
    from agneskernel.savings import yearly_savings

    try:
        s = yearly_savings(args.bill, args.share, args.speedup, price_per_kwh=args.kwh_price, bill_kwh=args.bill_kwh)
    except ValueError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 2
    console.print(("[red]" if s.loss else "[green]") + escape(s.describe()) + "[/]")
    console.print("[dim]saving = share x (1 - 1/speedup) x bill (Amdahl's law). Assumes the bill scales with "
                  "compute time; energy is estimated, not measured.[/]")
    return 0


def cmd_compare_models(args: argparse.Namespace) -> int:
    """N real runs per operator with each writer/repair pairing; saves results/compare_models.json."""
    from agneskernel import compare_models
    from agneskernel.registry import discover
    from agneskernel.roofline import machine_name

    settings = _with_max_rpm(get_settings(), args)
    operators = args.operator or sorted(discover()[0])
    try:
        AgnesClient(settings)  # fail now, not after the first run, if the key is missing
    except AgnesConfigError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 2
    db = args.db or str(Path(settings.db_path).with_name("compare_models.db"))
    pairs = compare_models.pairings(settings)
    total = len(operators) * args.n * len(pairs)
    console.print(f"Comparing {' vs '.join(p.label for p in pairs)} on {', '.join(operators)}: "
                  f"{args.n} run(s) each, {total} runs, real Agnes API. Runs are logged to {db}.")
    done = [0]

    def progress(op: str, p, run_id: int, status: str) -> None:
        done[0] += 1
        console.print(f"[{done[0]}/{total}] {op} with {p.label}: run #{run_id} {status}")

    with closing(Store(db)) as store:
        stats = compare_models.compare(operators, args.n, settings, store, lambda s: AgnesClient(s),
                                       default_benchmark(_threads(args)), on_run=progress)
    t = Table(title=f"Model comparison (n = {args.n} per pairing per operator)")
    for col in ("operator", "models", "n", "first try", "pass within budget", "avg rounds", "cost/run $", "API errors"):
        t.add_column(col)
    pct = lambda a, b: f"{a}/{b} ({a / b:.0%})" if b else "-"
    for s in stats:
        t.add_row(s.operator, s.pairing, str(s.n), pct(s.first_try_pass, s.n), pct(s.passed, s.n),
                  f"{s.mean_rounds:.2f}" if s.mean_rounds is not None else "-",
                  f"{s.cost_per_run:.5f}" if s.cost_per_run is not None else "-", str(s.api_errors))
    console.print(t)
    path = compare_models.save(stats, machine_name(), db)
    console.print(f"Saved {path.name} (shown at /board). Small n: read the counts, not only the percentages.")
    return 0


def cmd_memory(args: argparse.Namespace) -> int:
    """What the repair memory holds; --rebuild fills it from the runs already in the log."""
    from agneskernel import memory

    with closing(Store(get_settings().db_path)) as store:
        if args.rebuild:
            console.print(f"Remembered {memory.rebuild(store)} more repair(s) from the run log.")
        rows = store.repairs()
    t = Table(title=f"Repair memory: {len(rows)} repair(s)")
    for col in ("id", "run", "operator", "failure", "outcome", "error"):
        t.add_column(col)
    for r in rows:
        error = " ".join(r["error"].split())
        t.add_row(str(r["id"]), str(r["run_id"]), r["operator"], r["failure_type"], r["outcome"], escape(error[:90]))
    console.print(t)
    if not rows:
        console.print("Repairs are remembered as runs finish. `cli memory --rebuild` reads the ones already logged.")
    return 0


def cmd_memory_experiment(args: argparse.Namespace) -> int:
    """N real runs per operator with the repair memory off and on; saves results/memory_experiment.json."""
    from agneskernel import memory_experiment as me
    from agneskernel.registry import discover
    from agneskernel.roofline import machine_name

    settings = _with_max_rpm(get_settings(), args)
    operators = args.operator or sorted(discover()[0])
    try:
        AgnesClient(settings)  # fail now, not after the first run, if the key is missing
    except AgnesConfigError as e:
        console.print(f"[red]{escape(str(e))}[/]")
        return 2
    db = args.db or str(Path(settings.db_path).with_name("memory_experiment.db"))
    total, done = len(operators) * args.n * 2, [0]

    def progress(op: str, arm: str, run_id: int, status: str) -> None:
        done[0] += 1
        console.print(f"[{done[0]}/{total}] {op}, {arm}: run #{run_id} {status}")

    with closing(Store(db)) as store:
        if store.list_runs(1):
            raise ValueError(f"{db} already holds runs. Move it away or pass --db: an experiment starts empty.")
        started = me.copy_memory(Path(settings.db_path), store)
        console.print(f"Repair memory off vs on, on {', '.join(operators)}: {args.n} run(s) each, {total} runs, real "
                      f"Agnes API. The memory starts with {started} past repair(s). Logged to {db}.")
        stats = me.run_experiment(operators, args.n, settings, store, lambda s: AgnesClient(s),
                                  default_benchmark(_threads(args)), on_run=progress)
        prompts = me.prompts_with_examples(store, stats)
    totals = me.totals(stats)
    t = Table(title="Repair memory off vs on (all operators)")
    for col in ("arm", "n", "first try (control)", "within budget", "repaired / needed repair", "cost $", "API errors"):
        t.add_column(col)
    for x in totals:
        t.add_row(x.arm, str(x.n), f"{x.first_try}/{x.n}", f"{x.within_budget}/{x.n}",
                  f"{x.repaired}/{x.needed_repair}", f"{x.cost_usd:.5f}", str(x.api_errors))
    console.print(t)
    console.print(f"{prompts[1]} of {prompts[0]} repair prompts in the memory-on arm contained examples.")
    console.print(me.verdict(totals))
    path = me.save(stats, machine_name(), db, started, prompts)
    console.print(f"Saved {path.name} (shown at /board).")
    return 0


def cmd_new_op(args: argparse.Namespace) -> int:
    from agneskernel.scaffold import new_operator

    made = new_operator(args.name, args.expr, args.description, args.flops)
    console.print(f"[green]Created operator '{made.name}'[/] (the reference ran on {made.checked_cases} "
                  "generated cases, shape and dtype kept):")
    for p in (made.spec_path, made.module_path):
        console.print(f"  {p.relative_to(PACKAGE_DIR.parent)}")
    console.print(f"\nNext:\n  python -m agneskernel.cli run {made.name}          write a kernel with Agnes\n"
                  f"  python -m agneskernel.cli run {made.name} --code-file my_kernel.py   check your own kernel")
    console.print("[dim]Worth adding by hand (see the module docstring): operator-specific edge cases, "
                  "metamorphic RELATIONS, and exact() so small float64 cases get an ULP check on this Mac "
                  "(without it they are checked against the tolerance only).[/]")
    return 0


def cmd_redteam(args: argparse.Namespace) -> int:
    """Planted bugs (each must be caught at its EXPECT stage) and mutation testing of the gate."""
    from agneskernel.redteam import mutate
    from agneskernel.redteam.runner import (
        bug_files,
        bug_summary,
        mutation_summary,
        mutation_totals,
        run_bug,
        save_results,
    )

    ops = [args.operator] if args.operator else [p.stem for p in sorted(mutate.EXAMPLES_DIR.glob("*.py"))]
    data: dict = {"bugs": None, "mutation": {}}
    missed = 0
    if not args.no_bugs:
        files = [f for f in bug_files() if not args.operator or f.name.startswith(args.operator + "_")]
        console.print(f"Running {len(files)} planted bugs through the real checks (fresh hidden inputs each)...")
        t = Table(title="Planted bugs")
        for col in ("result", "bug file", "meant for", "caught at"):
            t.add_column(col, overflow="fold")
        results = []
        for f in files:
            r = run_bug(f)
            results.append(r)
            t.add_row("[green]caught[/]" if r.caught else "[red]MISSED[/]", escape(r.file), r.expect,
                      f"{r.caught_at or 'slipped through'} ({r.failure_type or 'passed'})")
        console.print(t)
        data["bugs"] = bug_summary(results)
        missed = len(results) - data["bugs"]["caught"]
        caught = data["bugs"]["caught"]
        console.print(f"[bold]caught {caught} / {len(results)}[/] planted bugs at their expected stage.")
    untriaged = 0
    if not args.no_mutants:
        triage = mutate.load_triage()
        for op in ops:
            mutants = mutate.generate_mutants(op)
            console.print(f"Mutation testing {op}: {len(mutants)} mutants, {args.workers} at a time...")
            report = mutate.run_mutants(op, mutants, workers=args.workers)
            data["mutation"][op] = summary = mutation_summary(report, triage)
            console.print(f"  {op}: killed {summary['killed']} / {summary['total']} ({summary['score']:.0%}), "
                          f"seed {summary['seed']}")
            for sv in summary["survivors"]:
                verdict = escape(f"[{sv['verdict']}]") if sv["verdict"] else "[red]\\[UNTRIAGED][/]"
                untriaged += sv["verdict"] is None
                console.print(f"    survived {verdict} {sv['id']}  {escape(sv['description'])}")
        tot = mutation_totals(data["mutation"])
        if tot["total"]:
            console.print(f"[bold]mutation score {tot['score']:.0%}[/] ({tot['killed']} / {tot['total']} killed); "
                          f"survivors: {tot['verdicts'] or 'none'}")
    path = save_results(data)
    console.print(f"Saved to {path.name}; see /redteam in the app.")
    if untriaged:
        console.print(f"[yellow]{untriaged} surviving mutant(s) are not triaged: add a verdict and reason to "
                      "agneskernel/redteam/survivors.yaml.[/]")
    return 1 if missed or untriaged else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agneskernel")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="write a kernel with Agnes, check it, repair on failure")
    run.add_argument("operator")
    run.add_argument("--dtype", action="append", choices=["float32", "float64"],
                     help="restrict to a dtype (repeatable); default: all in the spec")
    run.add_argument("--rounds", type=int, help="max repair rounds (default from config: 3)")
    run.add_argument("--show-code", action="store_true", help="print each candidate's code")
    run.add_argument("--max-rpm", type=float, metavar="N",
                     help="at most N Agnes requests per minute, retries included (default AGNES_MAX_RPM: 30; 0 = off)")
    run.add_argument("--candidates", type=int, metavar="N",
                     help="kernels to ask for per round; the fastest accepted is kept (default AGNES_CANDIDATES: 3)")
    run.add_argument("--local", action="store_true",
                     help="no internet: write with the backup model on this laptop (Ollama) instead of Agnes")
    run.add_argument("--no-memory", action="store_true", help="do not show or remember past repairs")
    run.add_argument("--code-file", help="check a local kernel file instead of calling the API")
    run.add_argument("--threads", type=int, help="benchmark threads for baseline AND kernel "
                     "(default AGNES_BENCH_THREADS, else all cores)")
    sub.add_parser("runs", help="list saved runs")
    rep = sub.add_parser("replay", help="re-run a saved run offline (no API calls)")
    rep.add_argument("source", help="run id from the local DB, or an exported .json file")
    rep.add_argument("--show-code", action="store_true", help="print each candidate's code")
    rep.add_argument("--threads", type=int, help="benchmark threads (default AGNES_BENCH_THREADS)")
    exp = sub.add_parser("export", help="save a run as JSON (the .db file is not in git)")
    exp.add_argument("run_id", type=int)
    exp.add_argument("-o", "--output", help="output path (default demo/run_<id>.json)")
    snap = sub.add_parser("snapshot", help="render exported runs as a static, read-only website")
    snap.add_argument("exports", nargs="+", help="exported run .json files (see `export`)")
    snap.add_argument("-o", "--output", default="docs", help="output folder (default docs/, for GitHub Pages)")
    ddb = sub.add_parser("demo-db", help="build demo/demo.db from exported runs")
    ddb.add_argument("exports", nargs="+", help="exported run .json files (see `export`)")
    ddb.add_argument("-o", "--output", default="demo/demo.db", help="output path (default demo/demo.db)")
    dm = sub.add_parser("demo", help="start the web app on throwaway copies of the demo data")
    dm.add_argument("--port", type=int, default=8000)
    kg = sub.add_parser("keygen", help="create the Ed25519 key pair that signs certificates")
    kg.add_argument("--force", action="store_true", help="replace an existing key (invalidates old certificates)")
    cert = sub.add_parser("certify", help="sign an approved run into kernels/approved/ (done on approval too)")
    cert.add_argument("run_id", type=int)
    cert.add_argument("--approver", help="name on the certificate (default: the reviewer recorded at approval)")
    cert.add_argument("--reverify", action="store_true",
                      help="re-check on fresh inputs even if the run has full evidence")
    cert.add_argument("--replace", action="store_true", help="replace an approved kernel that came from another run")
    vc = sub.add_parser("verify-cert", help="check certificate signatures and kernel hashes (runs nothing)")
    vc.add_argument("paths", nargs="*", help="kernels/approved/<op>/<dtype> folders (default: all)")
    ver = sub.add_parser("verify", help="re-check every approved kernel: certificate, gate, benchmark (no API)")
    ver.add_argument("--no-bench", action="store_true", help="skip timing (shared CI runners are too noisy)")
    ver.add_argument("--margin", type=float, default=0.15, help="allowed speed drop vs the certificate (default 0.15)")
    sub.add_parser("lab-record", help="check every ready-made break for real, for the public site's Break it page")
    sub.add_parser("sizes", help="time every approved kernel from tiny to large arrays: where does it start to win?")
    ve = sub.add_parser("verify-external", help="run kernels/external/ through the same gate and benchmark")
    ve.add_argument("--no-bench", action="store_true", help="skip timing")
    no = sub.add_parser("new-op", help="create a new operator (spec + module) from a NumPy expression of x")
    no.add_argument("name", help="operator name: lower case, digits and _ (becomes the file names)")
    no.add_argument("--expr", required=True,
                    help="the reference as a NumPy expression of a 2D array x, e.g. 'np.maximum(x, 0)' "
                         "or 'x - x.max(axis=-1, keepdims=True)'; it must keep x's shape and dtype")
    no.add_argument("--description", help="one sentence for the model (default: from the expression)")
    no.add_argument("--flops", type=int, default=1, help="floating-point operations per element (default 1)")
    rt = sub.add_parser("redteam", help="planted bugs + mutation testing of the gate (no API calls)")
    rt.add_argument("--operator", help="only this operator's bugs and mutants")
    rt.add_argument("--no-bugs", action="store_true", help="skip the hand-written bugs")
    rt.add_argument("--no-mutants", action="store_true", help="skip mutation testing")
    rt.add_argument("--workers", type=int, default=4, help="mutants checked at once (each in its own sandbox)")
    wk = sub.add_parser("worker", help="join a verification fleet: check approved kernels for a server (no API)")
    wk.add_argument("--server", required=True, help="the coordinator, e.g. http://192.168.1.20:8000")
    wk.add_argument("--token", help="fleet token (default AGNES_FLEET_TOKEN; see `fleet-token` on the coordinator)")
    wk.add_argument("--name", help="column name on the /fleet page (default: the CPU model)")
    wk.add_argument("--once", action="store_true", help="stop when there are no jobs left")
    wk.add_argument("--no-bench", action="store_true", help="check accuracy only, no timing")
    fr = sub.add_parser("fleet-run", help="offline worker: check every approved kernel here, save a file to upload")
    fr.add_argument("--out", required=True, help="file to write, e.g. result.json")
    fr.add_argument("--name", help="column name on the /fleet page (default: the CPU model)")
    fr.add_argument("--no-bench", action="store_true", help="check accuracy only, no timing")
    sub.add_parser("fleet-token", help="print the commands (with the token) that let other laptops join")
    sub.add_parser("board", help="results board: approved (else newest) result per operator x dtype x source")
    sv = sub.add_parser("savings", help="yearly saving from a speedup on part of a compute bill")
    sv.add_argument("--bill", type=float, required=True, help="yearly compute bill")
    sv.add_argument("--share", type=float, required=True, help="share of the bill spent in the operator (0-1)")
    sv.add_argument("--speedup", type=float, required=True, help="verified speedup of the operator")
    sv.add_argument("--kwh-price", type=float, help="price per kWh, for an energy estimate")
    sv.add_argument("--bill-kwh", type=float, help="yearly energy use in kWh, for an energy estimate")
    cm = sub.add_parser("compare-models", help="writer+repair model pairings over N real runs per operator")
    cm.add_argument("--operator", action="append", help="operator to compare (repeatable; default all)")
    cm.add_argument("-n", type=int, default=3, help="runs per pairing per operator (default 3)")
    cm.add_argument("--max-rpm", type=float, metavar="N", help="at most N Agnes requests per minute")
    cm.add_argument("--threads", type=int, help="benchmark threads (default AGNES_BENCH_THREADS)")
    cm.add_argument("--db", help="database for these runs (default compare_models.db next to the main one)")
    mem = sub.add_parser("memory", help="list the remembered repairs (no API)")
    mem.add_argument("--rebuild", action="store_true", help="also learn from the runs already in the log")
    mx = sub.add_parser("memory-experiment", help="repair memory off vs on over N real runs per operator")
    mx.add_argument("--operator", action="append", help="operator to use (repeatable; default all)")
    mx.add_argument("-n", type=int, default=3, help="runs per operator with and without memory (default 3)")
    mx.add_argument("--max-rpm", type=float, metavar="N", help="at most N Agnes requests per minute")
    mx.add_argument("--threads", type=int, help="benchmark threads (default AGNES_BENCH_THREADS)")
    mx.add_argument("--db", help="database for these runs (default memory_experiment.db next to the main one)")
    args = parser.parse_args(argv)
    commands = {"redteam": cmd_redteam, "run": cmd_run, "runs": cmd_runs, "replay": cmd_replay, "export": cmd_export,
                "snapshot": cmd_snapshot, "demo-db": cmd_demo_db, "demo": cmd_demo,
                "keygen": cmd_keygen, "certify": cmd_certify,
                "verify-cert": cmd_verify_cert, "verify": cmd_verify, "verify-external": cmd_verify_external,
                "board": cmd_board, "savings": cmd_savings, "compare-models": cmd_compare_models,
                "new-op": cmd_new_op, "sizes": cmd_sizes, "lab-record": cmd_lab_record,
                "worker": cmd_worker, "fleet-run": cmd_fleet_run,
                "fleet-token": cmd_fleet_token, "memory": cmd_memory,
                "memory-experiment": cmd_memory_experiment}
    try:
        return commands[args.command](args)
    except (FileNotFoundError, LookupError, ValueError) as e:  # bad operator / run id / file
        console.print(f"[red]{escape(str(e))}[/]")
        return 2
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped.[/]")
        return 130
    except Exception as e:  # last resort: one readable line, full traceback only on request
        if os.environ.get("AGNES_DEBUG"):
            raise
        console.print(f"[red]Unexpected error: {type(e).__name__}: {escape(str(e))}[/]\n"
                      "Run again with AGNES_DEBUG=1 to see the full traceback.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
