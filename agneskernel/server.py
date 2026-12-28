"""FastAPI app: start runs, watch them, review the result in a browser.

    .venv/bin/uvicorn agneskernel.server:app --port 8000      then open http://127.0.0.1:8000

JSON API
    POST /runs {operator, dtype}            start a run in the background -> {run_id}
    GET  /runs                              list runs
    GET  /runs/{id}                         one run with attempts, gate + bench results
    POST /runs/{id}/review {decision, note} approve | reject (only when awaiting_review)
HTML
    GET  /                                  front page: approved kernels, one run, certificate, red team (home.py)
    GET  /dashboard                         the run that needs attention, all runs, "start run" form
    GET  /runs/{id}/page                    run page: diff, accuracy, speedup, cost, review
    GET  /board                             results board, roofline of all kernels, savings calculator
    GET  /lab                               break a kernel, see which check stops it, see the fix (lab.py)
    GET  /fleet                             approved kernels x machines (M15; its API is in fleet/coordinator.py)

Design notes:
  * The API key stays on the server: it is read from .env by AgnesClient and never put in
    a template or a JSON response.
  * Runs execute one at a time (a lock). Two concurrent runs would fight for CPU and make
    each other's benchmark numbers meaningless, and would double the API request rate.
  * Each request/task opens its own SQLite connection; connections are not shared across
    threads.
  * The diff is rendered server-side with Python's difflib (no CDN), so the page also
    works offline during the demo.
"""

from __future__ import annotations

import difflib
import hashlib
import hmac
import json
import math
import threading
from base64 import b64encode
from collections import defaultdict
from collections.abc import Callable
from contextlib import asynccontextmanager, closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from markupsafe import Markup
from pydantic import BaseModel, Field

from agneskernel import lab, roofline, sizes
from agneskernel.agnes_client import AgnesClient, AgnesConfigError, AgnesReply, ChatClient, LocalModelError
from agneskernel.budget import time_budget
from agneskernel.certify import CertifyError, approved_dir, certify_run, shown, verify_dir
from agneskernel.config import get_settings
from agneskernel.energy import NOT_MEASURED
from agneskernel.fleet.coordinator import LanGuard, fleet_context
from agneskernel.fleet.coordinator import router as fleet_router
from agneskernel.gate import GateReport, coverage_lines
from agneskernel.home import display_name, home_context
from agneskernel.inputs import new_seed
from agneskernel.local_client import LocalClient, is_local
from agneskernel.pipeline import (
    HUMAN_EDIT,
    Benchmark,
    check_human_edit,
    default_benchmark,
    free_memory,
    run_pipeline,
)
from agneskernel.prompts import scrub_paths
from agneskernel.redact import redact
from agneskernel.registry import discover
from agneskernel.spec import load_spec
from agneskernel.store import Store
from agneskernel.types import ResultRow
from agneskernel.ui import (
    accuracy_heatmap,
    bench_ranges,
    highlight,
    kind_of,
    pipeline_graph,
    rate_bars,
    round_label,
    rounds_overview,
    token_bars,
)


def ui_extensions(pkg: Path = Path(__file__).parent) -> dict:
    """Teammates' UI add-ons (extension points): static/theme.css is inlined after the
    built-in styles, and every templates/partials/*.html is included at the end of the page.
    Inlined (not linked) so the static GitHub Pages snapshot gets them too."""
    css_file = pkg / "static" / "theme.css"
    css = css_file.read_text() if css_file.exists() else ""
    if "</" in css:  # would close the <style> tag and let HTML/JS in; CSS never needs it
        css = "/* theme.css ignored: it contains '</' */"
    partials = sorted(f"partials/{f.name}" for f in (pkg / "templates" / "partials").glob("*.html"))
    return {"theme_css": css, "partials": partials}


TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
# Tracebacks contain temp-dir and home paths; shorten them so the screen stays readable.
# Every error shown in a page also passes through redact (R9), even rows stored before it existed.
TEMPLATES.env.filters["scrub"] = lambda text: redact(scrub_paths(text))
# A 48-pixel copy of the film's first picture: the soft light behind every page except Home, which loads the film.
_seed = (Path(__file__).parent / "static" / "film_seed.webp").read_bytes()
FILM_SEED = "data:image/webp;base64," + b64encode(_seed).decode()
# Link targets. The static snapshot (snapshot.py) overrides these with relative paths.
TEMPLATES.env.globals.update(home="/", runs_url="/dashboard", run_url="/runs/{}/page", board_url="/board",
                             lab_url="/lab", proof_url="/proof", evidence_url="/evidence",
                             asset_url="/static/", film_seed=FILM_SEED, static=False)
TEMPLATES.env.globals.update(ui_extensions(), display_name=display_name)
ACTIVE = {"queued", "running"}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Background runs die with the server process; on start-up, close any left "running".
    with closing(open_store()) as store:
        store.mark_interrupted("Interrupted: the server stopped before this run finished.")
    yield


app = FastAPI(title="AgnesKernel", lifespan=lifespan)
app.add_middleware(LanGuard)      # other machines: read pages and use the worker API, nothing else
app.include_router(fleet_router)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")   # the font
_run_lock = threading.Lock()

# Swappable for tests (a FakeAgnesClient) without touching the network.
client_factory: Callable[[], ChatClient] = lambda: AgnesClient(get_settings())


def _local_client() -> ChatClient:
    """The backup model on this laptop, checked first so that a missing one is reported at once."""
    client = LocalClient(get_settings())
    client.check()
    return client


local_factory: Callable[[], ChatClient] = _local_client


def open_store() -> Store:
    return Store(get_settings().db_path)


class StartRun(BaseModel):
    operator: str = "softmax"
    dtype: Literal["both", "float32", "float64"] = "both"
    local: bool = False     # a person chose the backup model on this laptop; never set by the server itself


class EditIn(BaseModel):
    code: str = Field(min_length=1, max_length=20_000)
    editor: str | None = Field(default=None, max_length=80)   # named on the certificate (M14)


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = ""
    reviewer: str | None = Field(default=None, max_length=80)   # the approver named on the certificate
    attempt: int | None = None      # the kernel the person was looking at; refused if it is no longer the final one
    replaces: str | None = Field(default=None, max_length=64)   # the token of the replacement the person confirmed


# --- background work ----------------------------------------------------------------

def execute_run(run_id: int, operator: str, dtypes: list[str], seed: int, local: bool = False) -> None:
    """Runs in a worker thread after POST /runs has already answered."""
    with _run_lock, closing(open_store()) as store:
        try:
            client = local_factory() if local else client_factory()
        except (AgnesConfigError, LocalModelError) as e:
            store.finish_run(run_id, "error", error=str(e))
            return
        settings = get_settings()
        try:
            run_pipeline(load_spec(operator), client, store, dtypes,
                         max_repairs=settings.max_repair_rounds, seed=seed,
                         timeout_s=settings.sandbox_timeout_s,
                         benchmark=default_benchmark(settings.bench_threads), run_id=run_id,
                         budget_s=settings.run_budget_s or None,
                         candidates=settings.candidates, memory=settings.memory,
                         rechecks=settings.rechecks)
        except Exception as e:  # our bug, not the model's: never leave a run stuck "running"
            store.finish_run(run_id, "error", error=redact(f"Internal error: {type(e).__name__}: {e}"))


# --- view model shared by JSON and HTML ---------------------------------------------

def _loads(s: str | None):
    return json.loads(s) if s else None


def run_detail(store: Store, run_id: int) -> dict:
    run = store.get_run(run_id)
    if run is None:
        raise HTTPException(404, f"Run {run_id} not found")
    attempts = []
    for a in store.attempts(run_id):
        a = dict(a)
        a["gate"], a["bench"] = _loads(a.pop("gate_json")), _loads(a.pop("bench_json"))
        a["prompt"] = _loads(a["prompt"])
        a["error"], a["response"] = redact(a["error"]), redact(a["response"])  # R9, also for old rows
        a["memory"] = _loads(a.pop("memory_json"))
        attempts.append(a)
    for a in attempts:
        a["label"], a["kind"] = round_label(a, attempts), kind_of(a)
    final = next((a for a in attempts if a["id"] == run["final_attempt_id"]), None)
    run["error"] = redact(run["error"]) if run.get("error") else run.get("error")
    return {
        "duration_s": run_duration_s(run, attempts),
        "budget_s": get_settings().run_budget_s,
        **run,
        "dtypes": _loads(run["dtypes"]),
        "machine_info": _loads(run.pop("machine_info_json")),
        "attempts": attempts,
        "rounds": rounds_overview(attempts),
        "notes": [redact(n) for n in _loads(run.get("notes")) or []],
        "final_attempt": final,
        "reviews": store.reviews(run_id),
        "totals": {
            "prompt_tokens": sum(a["prompt_tokens"] for a in attempts),
            "completion_tokens": sum(a["completion_tokens"] for a in attempts),
            "reasoning_tokens": sum(a.get("reasoning_tokens") or 0 for a in attempts),
            "cost_usd": sum(a["cost_usd"] for a in attempts),
        },
    }


def _diff_table(old: str, new: str, old_label: str, new_label: str) -> str:
    return difflib.HtmlDiff(tabsize=4, wrapcolumn=70).make_table(
        old.splitlines(), new.splitlines(), old_label, new_label)


def _kind_counts(gate: dict) -> tuple[list[str], list[tuple[str, list[tuple[int, int]]]]]:
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for c in gate["cases"]:
        dtype, _, kind = c["name"].split("/")
        counts[(kind, dtype)][0] += c["passed"]
        counts[(kind, dtype)][1] += 1
    dtypes = sorted({d for _, d in counts})
    kinds = list(dict.fromkeys(k for k, _ in counts))
    return dtypes, [(k, [tuple(counts.get((k, d), (0, 0))) for d in dtypes]) for k in kinds]


def run_duration_s(run: dict, attempts: list[dict]) -> float | None:
    """Seconds from start to finish (R11). Runs recorded before finished_at existed fall back
    to their last attempt's timestamp, which is within a second of the end."""
    end = run.get("finished_at") or (attempts[-1]["created_at"] if attempts and run["status"] not in ACTIVE else None)
    if not end:
        return None
    return max((datetime.fromisoformat(end) - datetime.fromisoformat(run["created_at"])).total_seconds(), 0.0)


def is_benchmarked_faster(detail: dict) -> bool:
    """Approval needs proof of speed from the same run, not just accuracy: since M13 a 95% CI
    above 1x and no sanity failure. Runs benchmarked before M13 (no CI) keep the old rule."""
    final = detail.get("final_attempt") or {}
    b = final.get("bench") or {}
    if not b.get("ok"):
        return False
    if b.get("significant") is not None and b.get("suspicious"):  # before M13 "suspicious" meant > 50x
        return False
    significant = b.get("significant")
    return bool(significant) if significant is not None else (b.get("speedup") or 0) > 1.0


# --- JSON API -----------------------------------------------------------------------

@app.post("/runs", status_code=202)
def start_run(req: StartRun, background: BackgroundTasks) -> dict:
    try:
        spec = load_spec(req.operator)
    except FileNotFoundError:
        raise HTTPException(404, f"Unknown operator '{req.operator}'") from None
    dtypes = list(spec.dtypes) if req.dtype == "both" else [req.dtype]
    if req.local:
        try:
            local_factory()
        except LocalModelError as e:
            raise HTTPException(503, str(e)) from None
    seed = new_seed()
    with closing(open_store()) as store:
        run_id = store.create_run(spec.name, seed, dtypes, status="queued")
    background.add_task(execute_run, run_id, spec.name, dtypes, seed, req.local)
    return {"run_id": run_id, "status": "queued", "seed": seed}


@app.get("/runs")
def list_runs() -> list[dict]:
    with closing(open_store()) as store:
        return [{k: v for k, v in r.items() if k != "machine_info_json"} for r in store.list_runs()]


@app.get("/runs/{run_id}")
def get_run(run_id: int) -> dict:
    with closing(open_store()) as store:
        return run_detail(store, run_id)


def replacement(run: dict) -> dict | None:
    """What approving this run would replace: the approved kernels of the same operator and number
    types that came from another run. None if there are none. `token` stands for exactly those
    kernels, so a confirmation given for one kernel cannot replace a different one."""
    bench = (run.get("final_attempt") or {}).get("bench") or {}
    new = {c["dtype"]: c["speedup"] for c in bench.get("cases") or []}
    rows, shas = [], []
    for dtype in run["dtypes"]:
        folder = approved_dir() / run["operator"] / dtype
        try:
            cert = json.loads((folder / "certificate.json").read_text())["certificate"]
            old_run, old_speedup = cert["provenance"]["run_id"], cert["performance"]["speedup"]
            approver, sha = cert["approval"]["approver"], cert["kernel_sha256"]
        except FileNotFoundError:
            if not (folder / "kernel.py").exists():
                continue
            old_run = old_speedup = approver = sha = None      # a kernel without a certificate is still replaced
        except (ValueError, KeyError, TypeError):              # damaged certificate: say what we can
            old_run = old_speedup = approver = sha = None
        if old_run == run["id"]:
            continue
        rows.append({"dtype": dtype, "old_run": old_run, "old_speedup": old_speedup, "approver": approver,
                     "new_speedup": new.get(dtype)})
        shas.append(f"{dtype}:{old_run}:{sha}")
    if not rows:
        return None
    return {"operator": run["operator"], "new_run": run["id"], "rows": rows,
            "older": any(r["old_run"] and r["old_run"] > run["id"] for r in rows),
            "slower": any(r["old_speedup"] and r["new_speedup"] and r["new_speedup"] < r["old_speedup"] for r in rows),
            "token": hashlib.sha256("|".join(shas).encode()).hexdigest()}


@app.post("/runs/{run_id}/review")
def review_run(run_id: int, body: ReviewIn) -> dict:
    with closing(open_store()) as store:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"Run {run_id} not found")
        if run["status"] != "awaiting_review":
            raise HTTPException(409, f"Run {run_id} is '{run['status']}'; only runs awaiting review "
                                     "can be approved or rejected.")
        if body.decision == "approve" and not is_benchmarked_faster(run_detail(store, run_id)):
            raise HTTPException(409, f"Run {run_id} has no successful benchmark showing a speedup "
                                     "(it may predate the benchmark). It can be rejected, not approved.")
        if body.attempt is not None and body.attempt != run["final_attempt_id"]:
            raise HTTPException(409, "The kernel changed since you opened this page. Reload it and look again.")
        reviewer = (body.reviewer or "").strip() or None
        if body.decision == "approve":
            if not reviewer:
                raise HTTPException(422, "Enter your name first: it goes on the signed certificate.")
            replaced = replacement(run_detail(store, run_id))
            if replaced and not hmac.compare_digest(body.replaces or "", replaced["token"]):
                raise HTTPException(409, {"message": "Approving this run replaces an approved kernel.",
                                          "replacement": replaced})
        status = "approved" if body.decision == "approve" else "rejected_by_reviewer"
        if not store.decide(run_id, status, run["final_attempt_id"]):     # someone else was quicker
            raise HTTPException(409, "This run was decided or its kernel changed a moment ago. Reload the page.")
        store.add_review(run_id, body.decision, reviewer, body.note)
        out: dict = {"run_id": run_id, "status": status}
        if status == "approved":  # M14: sign it. Approval stands even if signing is not possible here.
            try:
                folders = certify_run(store, run_id, approver=reviewer, note=body.note)
                out["certificates"] = [shown(f) for f in folders]
            except CertifyError as e:
                out["not_certified"] = str(e)
        return out


@app.post("/runs/{run_id}/edit")
def edit_kernel(run_id: int, body: EditIn) -> dict:
    """Re-check a reviewer's edited kernel (same checks as model code, fresh hidden inputs).
    Synchronous: it takes about as long as one round, and the page waits for the answer."""
    with closing(open_store()) as store:
        run = store.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"Run {run_id} not found")
        if run["status"] != "awaiting_review":
            raise HTTPException(409, f"Run {run_id} is '{run['status']}'; only runs awaiting review can be edited.")
        # One sandbox job at a time: the CPU is shared with the benchmark, so overlapping
        # jobs would make both the timing and the timeout unreliable.
        if not _run_lock.acquire(blocking=False):
            raise HTTPException(409, "Another run is being checked right now. Try again when it finishes.")
        try:
            settings = get_settings()
            res = check_human_edit(load_spec(run["operator"]), store, run_id, body.code,
                                   benchmark=default_benchmark(settings.bench_threads),
                                   timeout_s=settings.sandbox_timeout_s, author=(body.editor or "").strip() or None,
                                   rechecks=settings.rechecks)
        finally:
            _run_lock.release()
        ev = res.eval
        return {"run_id": run_id, "attempt_id": res.attempt_id, "accepted": res.accepted, "seed": res.seed,
                "failure_type": ev.failure_type, "error": redact(scrub_paths(ev.error)),
                "speedup": ev.bench.speedup if ev.bench and ev.bench.ok else None}


# --- HTML ---------------------------------------------------------------------------

def run_summaries(store: Store, limit: int = 50) -> list[dict]:
    """Compact per-run facts for the run list and the sidebar tree."""
    out = []
    for r in store.list_runs(limit):
        attempts = store.attempts(r["id"])
        final = next((a for a in attempts if a["id"] == r["final_attempt_id"]), None)
        benched = final if final and final["bench_json"] else next(
            (a for a in reversed(attempts) if a["bench_json"]), None)
        bench = _loads(benched["bench_json"]) if benched else {}
        single = (bench.get("single_thread") or {}).get("speedup") if bench.get("ok") else None
        out.append({
            **{k: v for k, v in r.items() if k != "machine_info_json"},
            "n_attempts": len(attempts),
            "path": [r["result"] for r in rounds_overview(attempts)],
            "speedup": bench.get("speedup") if bench.get("ok") else None,
            "single": single,
            "cost": sum(a["cost_usd"] for a in attempts),
            "duration_s": run_duration_s(r, attempts),
        })
    return out


@app.get("/", response_class=HTMLResponse)
def home_page(request: Request):
    """Front page for a visitor: the results and why to trust them. Work happens on /dashboard."""
    with closing(open_store()) as store:
        return TEMPLATES.TemplateResponse(request, "home.html", home_context(store))


@app.get("/proof", response_class=HTMLResponse)
def proof_page(request: Request):
    """Three facts for a visitor, with links to the detail pages."""
    with closing(open_store()) as store:
        return TEMPLATES.TemplateResponse(request, "proof.html", home_context(store))


@app.get("/evidence", response_class=HTMLResponse)
def evidence_page(request: Request):
    """Every kernel raced, one run step by step, a certificate to tamper with, the red team."""
    with closing(open_store()) as store:
        return TEMPLATES.TemplateResponse(request, "evidence.html", home_context(store))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    """Working page: the dashboard of the run that most needs attention (all runs are a tab).
    With no runs yet it is the plain runs page with the Start control."""
    with closing(open_store()) as store:
        runs = run_summaries(store)
        fid = featured_run_id(runs)
        if fid is None:
            return TEMPLATES.TemplateResponse(request, "index.html", index_context(store))
        return TEMPLATES.TemplateResponse(request, "run.html", run_page_context(store, fid))


def featured_run_id(runs: list[dict]) -> int | None:
    """Newest run that is approved, or waiting and approvable (it has a benchmark), else the newest run.
    An old run nobody decided on must not hide a newer finished one: it stays listed under All runs."""
    ready = [r for r in runs if r["status"] in ("awaiting_review", "approved") and r["speedup"]]
    return (ready or runs)[0]["id"] if runs else None


def index_context(store: Store, run_url: str = "/runs/{}/page") -> dict:
    runs = run_summaries(store)
    operators = discover()[0]  # only operators whose spec AND module pass the contract
    by_status: dict[str, int] = defaultdict(int)
    for r in runs:
        by_status[r["status"]] += 1
    return {
        "runs": runs, "operators": operators, "by_status": dict(by_status), "nav": "runs",
        "candidates": get_settings().candidates,
        "writer_model": get_settings().writer_model, "repair_model": get_settings().repair_model,
        "rail_run_href": run_url.format(runs[0]["id"]) if runs else None, "human_edit": HUMAN_EDIT,
        "refresh": any(r["status"] in ACTIVE for r in runs),
    }


def redteam_context() -> dict:
    """What /redteam shows: the results `cli redteam` saved (it is never rerun from the page)."""
    from agneskernel.redteam.runner import load_results, mutation_totals

    results = load_results()
    if not results:
        return {"results": None}
    bugs = results.get("bugs")
    mutation = results.get("mutation") or {}
    stages: dict[str, int] = defaultdict(int)
    for b in (bugs or {}).get("bugs", []):
        if b["caught"]:
            stages[b["caught_at"]] += 1
    order = {"untriaged": 0, "weakness": 1, "within_tolerance": 2, "equivalent": 3}
    survivors = sorted((s for m in mutation.values() for s in m["survivors"]),
                       key=lambda s: (order[s["verdict"] or "untriaged"], s["id"]))
    return {"results": results, "bugs": bugs, "bug_stages": dict(stages), "mutation": mutation,
            "totals": mutation_totals(mutation), "survivors": survivors}


@app.get("/redteam", response_class=HTMLResponse)
def redteam_page(request: Request):
    return TEMPLATES.TemplateResponse(request, "redteam.html", redteam_context())


# --- /lab: break a kernel and watch the checks (nothing is stored or approved) --------------

_lab = lab.Memory()
_lab_phase = ""     # "writing" | "testing" | "timing" while /lab works, else "": what the page shows as steps


def _phase(name: str) -> None:
    global _lab_phase
    _lab_phase = name


def _lab_benchmark() -> Benchmark:
    """The normal benchmark; reaching it tells the page that the answers passed and timing has begun."""
    timed = default_benchmark(get_settings().bench_threads)

    def run(*args, **kwargs):
        _phase("timing")
        return timed(*args, **kwargs)
    return run


class _Writing:
    """The normal client; its reply tells the page that writing is over and testing has begun."""

    def __init__(self, client: ChatClient) -> None:
        self._client = client

    def chat(self, *args, **kwargs) -> AgnesReply:
        _phase("writing")
        reply = self._client.chat(*args, **kwargs)
        free_memory(self._client)
        _phase("testing")
        return reply


class LabCheck(BaseModel):
    operator: str = Field(max_length=80)
    code: str = Field(min_length=1, max_length=20_000)


class LabRepair(BaseModel):
    check_id: str = Field(max_length=64)
    local: bool = False     # as in StartRun


def _lab_spec(operator: str):
    if operator not in lab.operators():
        raise HTTPException(404, f"Unknown operator '{operator}'")
    return load_spec(operator)


@contextmanager
def _one_check_at_a_time():
    """Shares the runs' lock: two checks at once would spoil each other's timing."""
    if not _run_lock.acquire(blocking=False):
        raise HTTPException(409, "Another kernel is being checked right now. Try again when it finishes.")
    try:
        yield
    finally:
        _phase("")
        _run_lock.release()


@app.get("/lab/progress")
def lab_progress() -> dict:
    """What /lab is doing right now. The page asks while it waits, so its steps are real."""
    return {"phase": _lab_phase}


@app.get("/lab", response_class=HTMLResponse)
def lab_page(request: Request):
    settings = get_settings()
    return TEMPLATES.TemplateResponse(request, "lab.html", {
        "kernels": lab.page_data(), "max_rounds": settings.max_repair_rounds})


@app.post("/lab/check")
def lab_check(body: LabCheck) -> dict:
    """Synchronous like an edit: the page waits, usually 5 to 20 seconds."""
    spec, settings = _lab_spec(body.operator), get_settings()
    with _one_check_at_a_time():
        _phase("testing")
        ev, seed = lab.check(body.code, spec, _lab_benchmark(), settings.sandbox_timeout_s)
    good = lab.good_code(body.operator)
    return {**lab.verdict(ev, seed),
            "check_id": _lab.add(lab.Entry(body.operator, body.code, ev)),
            "fix": [] if ev.passed else lab.changed_lines(body.code, good)}


@app.post("/lab/repair")
def lab_repair(body: LabRepair) -> dict:
    """One repair round by the real repair model. The page asks again, up to the usual number of rounds."""
    entry, settings = _lab.get(body.check_id), get_settings()
    if entry is None:
        raise HTTPException(404, "That check is no longer remembered. Check the kernel again first.")
    if entry.ev.passed:
        raise HTTPException(409, "That kernel passed: there is nothing to repair.")
    if entry.round >= settings.max_repair_rounds:
        raise HTTPException(409, f"There were already {settings.max_repair_rounds} tries at this kernel.")
    spec = _lab_spec(entry.operator)
    with _one_check_at_a_time(), time_budget(settings.run_budget_s or None):
        try:
            client = local_factory() if body.local else client_factory()
        except (AgnesConfigError, LocalModelError) as e:
            raise HTTPException(503, redact(str(e))) from None
        try:
            reply, code, ev, seed = lab.repair_round(entry, spec, _Writing(client), _lab_benchmark(),
                                                     settings.sandbox_timeout_s)
        except LocalModelError as e:
            raise HTTPException(502, redact(str(e))) from None
        except Exception as e:      # no internet, bad key, rate limit: the page still has our own fix to show
            why = redact(scrub_paths(f"The repair by Agnes did not finish. {type(e).__name__}: {e}"))
            raise HTTPException(502, why) from None
    new = lab.Entry(entry.operator, code or entry.code, ev, entry.round + 1)
    return {**lab.verdict(ev, seed), "check_id": _lab.add(new), "round": new.round, "code": code, "model": reply.model,
            "tokens": reply.prompt_tokens + reply.completion_tokens, "cost_usd": reply.cost_usd,
            "diff": lab.changed_lines(entry.code, code) if code else []}


@app.get("/fleet", response_class=HTMLResponse)
def fleet_page(request: Request):
    return TEMPLATES.TemplateResponse(request, "fleet.html", fleet_context())


DEFAULT_SAVINGS = {"bill": "1000000", "share": "0.2", "speedup": "1.5"}   # strings: shown as typed


def board_roofline_svg(rows: list[ResultRow]) -> tuple[Markup | None, int]:
    """Every verified kernel (and its baseline) on this machine's roofline. Points measured on
    another machine are left out (its roof is different); returns (svg, how many were left out)."""
    here = roofline.machine_name()
    points, elsewhere = [], 0
    for r in rows:
        if not r.roof:
            continue
        if r.machine != here:
            elsewhere += 1
            continue
        label = f"{r.operator} {r.dtype}" + ("" if r.source == "agnes" else f" ({r.source})")
        points += [{"label": label, "side": side, "quiet": r.source != "agnes", **r.roof[key]}
                   for side, key in (("baseline", "baseline"), ("kernel", "kernel")) if key in r.roof]
    if not points:
        return None, elsewhere
    try:
        return Markup(roofline.plot_svg(points, roofline.machine_peaks(),
                                        title=f"All verified kernels, measured on {here}")), elsewhere
    except Exception:  # a missing plot must never break the page
        return None, elsewhere


def board_context(store: Store, query: dict | None = None) -> dict:
    """Rows for /board (Agnes runs + external kernels), the roofline, the savings calculator
    (inputs from the query string, so it works without JavaScript) and the model comparison."""
    from agneskernel import compare_models
    from agneskernel.results import load_external
    from agneskernel.savings import yearly_savings

    rows = store.latest_results() + load_external()
    rows.sort(key=lambda r: (r.operator, r.dtype, r.source != "agnes", r.source))
    faster = [r for r in rows if r.speedup]
    q = {k: v for k, v in (query or {}).items() if v not in (None, "")}
    form = {**{k: str(v) for k, v in DEFAULT_SAVINGS.items()}, **{k: q[k] for k in ("bill", "share", "speedup",
                                                                                      "kwh_price") if k in q}}
    picked = next((r for r in faster if f"{r.operator}/{r.dtype}/{r.source}" == q.get("pick")), None)
    if picked:
        form["speedup"] = f"{picked.speedup:.3f}"
    try:
        savings, savings_error = yearly_savings(form["bill"], form["share"], form["speedup"],
                                                price_per_kwh=form.get("kwh_price") or None), None
    except ValueError as e:
        savings, savings_error = None, str(e)
    svg, elsewhere = board_roofline_svg(rows)
    # The tiles speak for Agnes only: kernels people wrote by hand are rows on the board, not Agnes's result.
    agnes = [r for r in rows if r.source == "agnes"]
    agnes_faster = [r for r in agnes if r.speedup]
    geo = math.exp(sum(math.log(r.speedup) for r in agnes_faster) / len(agnes_faster)) if agnes_faster else None
    return {"nav": "board", "rows": rows, "faster": faster, "geo_speedup": geo,
            "agnes": agnes, "agnes_faster": agnes_faster,
            "first_try": (sum(r.first_try_pass for r in agnes), len(agnes)),
            "total_cost": sum({r.run_id: r.cost_usd for r in agnes}.values()),
            "roofline_svg": svg, "roof_elsewhere": elsewhere, "machine": roofline.machine_name(),
            "form": form, "pick": q.get("pick", ""), "savings": savings, "savings_error": savings_error,
            "comparison": compare_models.load(), **_memory_context(), **_sizes_context()}


def _sizes_context() -> dict:
    """The speed of every approved kernel from small to large arrays (`cli sizes`), or an empty list."""
    measured = sizes.load()
    return {"sizes": sizes.approved_only(measured), "sizes_info": measured, "size_steps": sizes.STEPS}


def _memory_context() -> dict:
    """The repair-memory experiment (M16) and its plot, or None when it has not been run."""
    from agneskernel import memory_experiment

    data = memory_experiment.load()
    if data is None:
        return {"memory_exp": None}
    groups = [{"label": label, "bars": [
        {"label": t["arm"].removeprefix("memory "), "k": t[k], "n": t[n], "ci": t[ci]} for t in data["totals"]]}
        for label, k, n, ci in (("First try (control)", "first_try", "n", "first_try_ci"),
                                ("Within 3 repairs", "within_budget", "n", "within_budget_ci"),
                                ("Repaired after failing", "repaired", "needed_repair", "repaired_ci"))]
    return {"memory_exp": data, "memory_svg": rate_bars(groups)}


@app.get("/board", response_class=HTMLResponse)
def board_page(request: Request):
    with closing(open_store()) as store:
        return TEMPLATES.TemplateResponse(request, "board.html", board_context(store, dict(request.query_params)))


@app.get("/runs/{run_id}/page", response_class=HTMLResponse)
def run_page(request: Request, run_id: int):
    with closing(open_store()) as store:
        return TEMPLATES.TemplateResponse(request, "run.html", run_page_context(store, run_id))


def run_certificates(run_id: int) -> list[dict]:
    """Approved-kernel folders whose certificate names this run, each with its check result."""
    out = []
    for folder in approved_dir().glob("*/*"):
        cert = folder / "certificate.json"
        if not cert.exists():
            continue
        try:
            payload = json.loads(cert.read_text()).get("certificate") or {}
        except json.JSONDecodeError:
            continue
        if (payload.get("provenance") or {}).get("run_id") == run_id:
            check = verify_dir(folder)
            out.append({"path": shown(folder),
                        "dtype": payload.get("dtype"), "ok": check.ok, "problems": check.problems,
                        "approver": (payload.get("approval") or {}).get("approver"),
                        "author": (payload.get("provenance") or {}).get("kernel_author")})
    return sorted(out, key=lambda c: c["dtype"] or "")


def run_roofline_svg(bench: dict, operator: str) -> Markup | None:
    """This run's baseline and kernel on this machine's roofline, or None without data."""
    points = []
    for c in bench.get("cases") or []:
        for side, key in (("baseline", "baseline_roof"), ("kernel", "candidate_roof")):
            r = c.get(key)
            if r and r["intensity"] > 0:
                points.append({"label": f"{operator} {c['dtype']}", "side": side,
                               "intensity": r["intensity"], "gflops": r["achieved_gflops"]})
    if not points:
        return None
    try:
        return Markup(roofline.plot_svg(points, roofline.machine_peaks()))
    except Exception:  # a missing plot must never break the page
        return None


def agnes_unreachable(run: dict) -> bool:
    """The run ended because Agnes did not answer, so the page may offer the backup model on this laptop."""
    if run["status"] != "error" or any(is_local(a["model"]) for a in run["attempts"]):
        return False
    return (run["error"] or "").startswith("Round ") and "Agnes" in run["error"]


def run_page_context(store: Store, run_id: int, run_url: str = "/runs/{}/page") -> dict:
    d = run_detail(store, run_id)
    spec = load_spec(d["operator"])
    final = d["final_attempt"]
    shown = final if final and final.get("code") else next(
        (a for a in reversed(d["attempts"]) if a.get("code")), None)
    gate_attempt = shown if shown and shown["gate"] else next(
        (a for a in reversed(d["attempts"]) if a["gate"]), None)

    # Each attempt is diffed against the one it repairs (before M16: the previous one that had
    # code), or the reference for round 0, so a round shows exactly what the model changed.
    diffs: dict[int, tuple[str, str]] = {}
    reference = prev = (spec.reference_source(), f"reference ({spec.baseline})")
    coded = {a["id"]: (a["code"], f"attempt {a['label']}") for a in d["attempts"] if a.get("code")}
    for a in d["attempts"]:
        if a["id"] in coded:
            base_code, base_label = reference if a["round"] == 0 else coded.get(a["base_id"], prev)
            diffs[a["id"]] = (base_label, _diff_table(base_code, a["code"], base_label, coded[a["id"]][1]))
            prev = coded[a["id"]]

    selected = (shown or (d["attempts"][-1] if d["attempts"] else None))
    heat = accuracy_heatmap(gate_attempt["gate"], spec.tolerance_for) if gate_attempt else None
    bench = shown.get("bench") if shown else None
    bench = bench if bench and bench.get("ok") else None
    return {
        **index_context(store, run_url),  # the All runs / How it works tabs and the run picker
        "nav": "run", "rail_run_href": run_url.format(run_id),
        "graph": pipeline_graph(d["attempts"], d["status"], selected["id"] if selected else None,
                                d["final_attempt_id"]),
        "selected_id": selected["id"] if selected else None,
        "ref_html": highlight(spec.reference_source()),
        "baseline": spec.baseline,
        "roofline_svg": run_roofline_svg(bench, d["operator"]) if bench else None,
        "energy_note": NOT_MEASURED,
        "certificates": run_certificates(run_id) if d["status"] == "approved" else [],
        "ulp_k": f"{spec.ulp_k:g}",
        "coverage": coverage_lines(GateReport.model_validate(gate_attempt["gate"])) if gate_attempt else [],
        "code_html": {a["id"]: highlight(a["code"]) for a in d["attempts"] if a.get("code")},
        "run": d,
        "shown": shown,
        "main_diff": _diff_table(spec.reference_source(), shown["code"], "reference (NumPy)",
                                 f"candidate, attempt {shown['label']} (Numba)") if shown else None,
        "diffs": diffs,
        "gate_attempt": gate_attempt,
        "kind_counts": _kind_counts(gate_attempt["gate"]) if gate_attempt else None,
        "refresh": d["status"] in ACTIVE,
        "offer_local": agnes_unreachable(d),
        "can_approve": is_benchmarked_faster(d),
        # Edit before approve: only while a person still has to decide, and only in the live app.
        "can_edit": d["status"] == "awaiting_review" and bool(shown and shown.get("code")),
        "heat": heat,
        "bench": bench,
        **_overview_charts(d["attempts"], bench),
    }


def _overview_charts(attempts: list[dict], bench: dict | None) -> dict:
    """Headline numbers and the two small SVG charts on the Details tab (all from stored data)."""
    st = (bench or {}).get("single_thread") or {}
    single = {c["dtype"]: c["speedup"] for c in st.get("cases", [])} if st.get("ok") else {}
    return {
        "single": single,
        # the dtype whose speedup is the headline (the slowest one)
        "headline": min(bench["cases"], key=lambda c: c["speedup"]) if bench and bench.get("cases") else None,
        "charts": {
            "bench": bench_ranges(bench) if bench else None,
            "tokens": token_bars(attempts),
        },
    }
