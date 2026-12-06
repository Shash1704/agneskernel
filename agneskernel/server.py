"""FastAPI app: start runs, watch them, review the result in a browser.

    .venv/bin/uvicorn agneskernel.server:app --port 8000      then open http://127.0.0.1:8000

JSON API
    POST /runs {operator, dtype}            start a run in the background -> {run_id}
    GET  /runs                              list runs
    GET  /runs/{id}                         one run with attempts, gate + bench results
    POST /runs/{id}/review {decision, note} approve | reject (only when awaiting_review)
HTML
    GET  /                                  run list + "start run" form
    GET  /runs/{id}/page                    run page: diff, accuracy, speedup, cost, review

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
import json
import threading
from collections import defaultdict
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Callable, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from agneskernel.agnes_client import AgnesClient, AgnesConfigError, ChatClient
from agneskernel.config import SPECS_DIR, get_settings
from agneskernel.inputs import new_seed
from agneskernel.pipeline import default_benchmark, run_pipeline
from agneskernel.prompts import scrub_paths
from agneskernel.spec import load_spec
from agneskernel.store import Store
from agneskernel.ui import (accuracy_heatmap, bench_ranges, highlight, pipeline_graph, repair_path, ring,
                            sparkbars, token_bars)

TEMPLATES = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
# Tracebacks contain temp-dir and home paths; shorten them so the screen stays readable.
TEMPLATES.env.filters["scrub"] = scrub_paths
# Link targets. The static snapshot (snapshot.py) overrides these with relative paths.
TEMPLATES.env.globals.update(home="/", run_url="/runs/{}/page", static=False)
ACTIVE = {"queued", "running"}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Background runs die with the server process; on start-up, close any left "running".
    with closing(open_store()) as store:
        store.mark_interrupted("Interrupted: the server stopped before this run finished.")
    yield


app = FastAPI(title="AgnesKernel", lifespan=lifespan)
_run_lock = threading.Lock()

# Swappable for tests (a FakeAgnesClient) without touching the network.
client_factory: Callable[[], ChatClient] = lambda: AgnesClient(get_settings())


def open_store() -> Store:
    return Store(get_settings().db_path)


class StartRun(BaseModel):
    operator: str = "softmax"
    dtype: Literal["both", "float32", "float64"] = "both"


class ReviewIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = ""
    reviewer: str | None = None


# --- background work ----------------------------------------------------------------

def execute_run(run_id: int, operator: str, dtypes: list[str], seed: int) -> None:
    """Runs in a worker thread after POST /runs has already answered."""
    with _run_lock, closing(open_store()) as store:
        try:
            client = client_factory()
        except AgnesConfigError as e:
            store.finish_run(run_id, "error", error=str(e))
            return
        settings = get_settings()
        try:
            run_pipeline(load_spec(operator), client, store, dtypes,
                         max_repairs=settings.max_repair_rounds, seed=seed,
                         timeout_s=settings.sandbox_timeout_s,
                         benchmark=default_benchmark(settings.bench_threads), run_id=run_id)
        except Exception as e:  # our bug, not the model's: never leave a run stuck "running"
            store.finish_run(run_id, "error", error=f"Internal error: {type(e).__name__}: {e}")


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
        attempts.append(a)
    final = next((a for a in attempts if a["id"] == run["final_attempt_id"]), None)
    return {
        **run,
        "dtypes": _loads(run["dtypes"]),
        "machine_info": _loads(run.pop("machine_info_json")),
        "attempts": attempts,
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


def is_benchmarked_faster(detail: dict) -> bool:
    """Approval needs proof of speed from the same run, not just accuracy."""
    final = detail.get("final_attempt") or {}
    b = final.get("bench") or {}
    return bool(b.get("ok")) and (b.get("speedup") or 0) > 1.0


# --- JSON API -----------------------------------------------------------------------

@app.post("/runs", status_code=202)
def start_run(req: StartRun, background: BackgroundTasks) -> dict:
    try:
        spec = load_spec(req.operator)
    except FileNotFoundError:
        raise HTTPException(404, f"Unknown operator '{req.operator}'")
    dtypes = list(spec.dtypes) if req.dtype == "both" else [req.dtype]
    seed = new_seed()
    with closing(open_store()) as store:
        run_id = store.create_run(spec.name, seed, dtypes, status="queued")
    background.add_task(execute_run, run_id, spec.name, dtypes, seed)
    return {"run_id": run_id, "status": "queued", "seed": seed}


@app.get("/runs")
def list_runs() -> list[dict]:
    with closing(open_store()) as store:
        return [{k: v for k, v in r.items() if k != "machine_info_json"} for r in store.list_runs()]


@app.get("/runs/{run_id}")
def get_run(run_id: int) -> dict:
    with closing(open_store()) as store:
        return run_detail(store, run_id)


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
        store.add_review(run_id, body.decision, body.reviewer, body.note)
        status = "approved" if body.decision == "approve" else "rejected_by_reviewer"
        store.set_status(run_id, status)
        return {"run_id": run_id, "status": status}


# --- HTML ---------------------------------------------------------------------------

def run_summaries(store: Store, limit: int = 50) -> list[dict]:
    """Compact per-run facts for the run list and the sidebar tree."""
    out = []
    for r in store.list_runs(limit):
        attempts = store.attempts(r["id"])
        bench = next((_loads(a["bench_json"]) for a in reversed(attempts) if a["bench_json"]), None) or {}
        single = (bench.get("single_thread") or {}).get("speedup") if bench.get("ok") else None
        out.append({
            **{k: v for k, v in r.items() if k != "machine_info_json"},
            "n_attempts": len(attempts),
            "path": [a["failure_type"] or "verified" for a in attempts],
            "speedup": bench.get("speedup") if bench.get("ok") else None,
            "single": single,
            "cost": sum(a["cost_usd"] for a in attempts),
        })
    return out


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    """Landing page: the dashboard of the run that most needs attention (all runs are a tab).
    With no runs yet it is the plain runs page with the Start control."""
    with closing(open_store()) as store:
        runs = run_summaries(store)
        fid = featured_run_id(runs)
        if fid is None:
            return TEMPLATES.TemplateResponse(request, "index.html", index_context(store))
        return TEMPLATES.TemplateResponse(request, "run.html", run_page_context(store, fid))


def featured_run_id(runs: list[dict]) -> int | None:
    """Newest run waiting for review that has a benchmark (so it can be approved), else the newest run."""
    ready = [r for r in runs if r["status"] == "awaiting_review" and r["speedup"]]
    return (ready or runs)[0]["id"] if runs else None


def index_context(store: Store, run_url: str = "/runs/{}/page") -> dict:
    runs = run_summaries(store)
    operators = sorted(p.stem for p in SPECS_DIR.glob("*.yaml"))
    by_status: dict[str, int] = defaultdict(int)
    for r in runs:
        by_status[r["status"]] += 1
    return {
        "runs": runs, "operators": operators, "by_status": dict(by_status), "nav": "runs",
        "writer_model": get_settings().writer_model, "repair_model": get_settings().repair_model,
        "rail_run_href": run_url.format(runs[0]["id"]) if runs else None,
        "refresh": any(r["status"] in ACTIVE for r in runs),
    }


@app.get("/runs/{run_id}/page", response_class=HTMLResponse)
def run_page(request: Request, run_id: int):
    with closing(open_store()) as store:
        return TEMPLATES.TemplateResponse(request, "run.html", run_page_context(store, run_id))


def run_page_context(store: Store, run_id: int, run_url: str = "/runs/{}/page") -> dict:
    d = run_detail(store, run_id)
    spec = load_spec(d["operator"])
    final = d["final_attempt"]
    shown = final if final and final.get("code") else next(
        (a for a in reversed(d["attempts"]) if a.get("code")), None)
    gate_attempt = next((a for a in reversed(d["attempts"]) if a["gate"]), None)

    # Each attempt is diffed against the previous attempt that had code (or the reference
    # for the first one), so a repair round shows exactly what the repair model changed.
    diffs: dict[int, tuple[str, str]] = {}
    prev_code, prev_label = spec.reference_source(), "reference (NumPy)"
    for a in d["attempts"]:
        if a.get("code"):
            diffs[a["id"]] = (prev_label, _diff_table(prev_code, a["code"], prev_label, f"attempt {a['round']}"))
            prev_code, prev_label = a["code"], f"attempt {a['round']}"

    selected = (shown or (d["attempts"][-1] if d["attempts"] else None))
    heat = accuracy_heatmap(gate_attempt["gate"], spec.tolerance_for) if gate_attempt else None
    bench = shown.get("bench") if shown else None
    bench = bench if bench and bench.get("ok") else None
    return {
        **index_context(store, run_url),  # the All runs / How it works tabs and the run picker
        "nav": "run", "rail_run_href": run_url.format(run_id),
        "graph": pipeline_graph(d["attempts"], d["status"], selected["id"] if selected else None),
        "selected_id": selected["id"] if selected else None,
        "ref_html": highlight(spec.reference_source()),
        "code_html": {a["id"]: highlight(a["code"]) for a in d["attempts"] if a.get("code")},
        "run": d,
        "shown": shown,
        "main_diff": _diff_table(spec.reference_source(), shown["code"], "reference (NumPy)",
                                 f"candidate, attempt {shown['round']} (Numba)") if shown else None,
        "diffs": diffs,
        "gate_attempt": gate_attempt,
        "kind_counts": _kind_counts(gate_attempt["gate"]) if gate_attempt else None,
        "refresh": d["status"] in ACTIVE,
        "can_approve": is_benchmarked_faster(d),
        "heat": heat,
        "bench": bench,
        **_overview_charts(d["attempts"], heat, bench),
    }


def _overview_charts(attempts: list[dict], heat: dict | None, bench: dict | None) -> dict:
    """Numbers and small SVG charts for the overview dashboard (all from data already stored)."""
    st = (bench or {}).get("single_thread") or {}
    single = {c["dtype"]: c["speedup"] for c in st.get("cases", [])} if st.get("ok") else {}
    cells = list(heat["cells"].values()) if heat else []
    n_fail = sum(not c["passed"] for c in cells)
    return {
        "single": single,
        # the dtype whose speedup is the headline (the slowest one)
        "headline": min(bench["cases"], key=lambda c: c["speedup"]) if bench and bench.get("cases") else None,
        "charts": {
            "acc_spark": sparkbars([c["t"] + 0.04 for c in cells],
                                   hot={i for i, c in enumerate(cells) if not c["passed"]}) if cells else None,
            "speed_spark": sparkbars([c["speedup"] for c in bench["cases"]] + list(single.values()),
                                     hot={i for i, v in enumerate([c["speedup"] for c in bench["cases"]]
                                                                   + list(single.values())) if v <= 1})
                           if bench else None,
            "token_spark": sparkbars([a["prompt_tokens"] + a["completion_tokens"] for a in attempts],
                                     hot={i for i, a in enumerate(attempts) if a["failure_type"]}),
            "ring_pass": ring((len(cells) - n_fail) / len(cells) if cells else 0, "pass"),
            "ring_fail": ring(n_fail / len(cells) if cells else 0, "fail"),
            "repair": repair_path(attempts),
            "bench": bench_ranges(bench) if bench else None,
            "tokens": token_bars(attempts),
        },
    }
