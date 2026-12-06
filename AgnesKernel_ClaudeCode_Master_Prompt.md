# AgnesKernel — Master Prompt for Claude Code

> Paste everything below the line into Claude Code at the root of an empty repo (or save it as `CLAUDE.md` in the repo root so every session reads it). Then start with: **"Read CLAUDE.md and do Milestone 1. Stop after it and show me the test output."**

---

## 1. Who you are working with

You are the lead engineer pairing with **Team The Companions** 

- Explain non-obvious decisions in 1–2 lines inside code comments or your reply. We are learning; we must be able to defend every line to judges.
- Prefer simple, readable Python over clever abstractions.
- **Review 1 is in about 5 days.** Scope discipline matters more than features. If something is not needed for the current milestone, do not build it.

## 2. What we are building

AgnesKernel rewrites slow numerical / AI operators into faster kernels **on the same CPU**, using Agnes AI models, and accepts a rewrite only if it:

1. compiles and runs inside a sandbox,
2. matches the reference implementation **within stated FP32/FP64 tolerances** on hidden, randomized and edge-case inputs,
3. is actually faster under a fair benchmark,
4. is approved by a human in a diff screen.

Failed candidates are repaired in a loop: compiler errors and numerical residuals are sent back to a cheaper repair model, up to 3 rounds.

**Language rule:** never claim the kernel is "proven" equivalent. It is "verified within tolerance on the test suite." Use this wording in code, logs, README and UI.

### Operators (in priority order)

1. **Fused softmax** (row-wise, numerically stable) — Review 1 target.
2. **Sparse matrix × dense matrix**, CSR format — after softmax works.
3. **2D 5-point stencil** (Jacobi-style update with fixed boundaries) — stretch.

### Models (Agnes AI, OpenAI-compatible API)

- Base URL: `https://apihub.agnes-ai.com/v1`, endpoint `/chat/completions`, header `Authorization: Bearer $AGNES_API_KEY`.
- Writer model: `agnes-3.0-flash`. Repair model: `agnes-2.5-flash`.
- Read model IDs, base URL and key from environment variables (`AGNES_BASE_URL`, `AGNES_WRITER_MODEL`, `AGNES_REPAIR_MODEL`, `AGNES_API_KEY`) so we can change them without code edits.
- Use the official `openai` Python package with `base_url` set. Do not hardcode the key anywhere.
- Assume a free-tier limit around 30 requests/minute. Implement bounded exponential backoff with jitter on HTTP 429 and 503 (max 5 retries, cap 30 s).
- Record `usage.prompt_tokens` and `usage.completion_tokens` from every response. Compute cost from per-million-token prices set in config (default writer: $0.05 input / $0.15 output per 1M tokens; repair: configurable, default 0).

## 3. Tech stack (do not add more without asking)

- Python 3.11+, `numpy`, `numba`, `scipy` (CSR only), `openai`, `fastapi`, `uvicorn`, `pydantic` v2, `python-dotenv`, `pytest`, `rich` (CLI output).
- Storage: SQLite via the standard `sqlite3` module.
- UI: one server-rendered HTML page (Jinja2) plus a small vanilla JS diff view (`diff2html` from a CDN is fine). No React, no build step.
- Kernel languages: **Numba first** (`@njit`, optional `parallel=True` + `prange`). C++/OpenMP via `torch.utils.cpp_extension` is **post-Review-1 only**, behind a flag.
- Target OS for benchmarks: Linux or WSL2.

## 4. Repository layout

```
agneskernel/
  __init__.py
  config.py            # env vars, tolerances, prices, limits
  specs/               # one YAML per operator
    softmax.yaml
    spmm_csr.yaml
    stencil2d.yaml
  operators/           # reference implementations (NumPy)
    softmax.py
    spmm_csr.py
    stencil2d.py
  agnes_client.py      # API calls, retries, token + cost accounting
  prompts.py           # write + repair prompt templates
  extract.py           # pull the code block out of a model reply
  safety.py            # AST scan + blocked imports/calls
  sandbox.py           # run candidate in subprocess with limits
  inputs.py            # hidden test-input generator
  gate.py              # accuracy gate
  bench.py             # fair benchmark harness
  pipeline.py          # orchestrates write -> run -> gate -> repair -> bench
  store.py             # SQLite run log
  cli.py               # `python -m agneskernel.cli run softmax`
  server.py            # FastAPI app
  templates/index.html
  templates/run.html
tests/
  test_gate.py
  test_safety.py
  test_sandbox.py
  test_bench.py
  test_pipeline_offline.py   # uses a fake Agnes client
.env.example
README.md
CLAUDE.md (this file)
```

## 5. Component specs

### 5.1 Operator spec (`specs/*.yaml`)

```yaml
name: softmax
reference: agneskernel.operators.softmax:softmax_ref
signature: "def kernel(x: np.ndarray) -> np.ndarray"
description: "Row-wise softmax over the last axis of a 2D array."
dtypes: [float32, float64]
shapes: [[1, 7], [64, 1023], [512, 4096]]
tolerances:
  float32: {rtol: 1.0e-5, atol: 1.0e-6}
  float64: {rtol: 1.0e-10, atol: 1.0e-12}
allowed_backends: [numba]
```

Load into a pydantic `OperatorSpec` model. Every component takes this object, never raw dicts.

### 5.2 Prompts (`prompts.py`)

- **Write prompt** gives: the reference source code, signature, dtypes, shapes, tolerance, target backend (Numba), and rules:
  - Return exactly one ```python code block defining `kernel` with the given signature.
  - Use only `numpy`, `numba`, `math`.
  - Do **not** import or call the reference, read/write files, use the network, use global caches, or special-case input values/shapes.
  - Do **not** use `fastmath=True`.
  - Keep numerical stability (e.g. subtract the row max in softmax).
  - Aim for speed: loop fusion, contiguous access, `parallel=True` with `prange` where safe.
- **Repair prompt** gives: the previous code, the failure type (`syntax`, `compile`, `runtime`, `timeout`, `safety`, `accuracy`, `slower`), the error text (truncated to ~2,000 chars), and for accuracy failures a residual summary: max-abs error, relative L2 error, worst input case name, and the index/value of the worst element. Never send the hidden test arrays themselves.
- Keep prompts as plain f-string templates with a short docstring each, so the team can edit them.

### 5.3 Safety (`safety.py`)

Parse the candidate with `ast` before running. Reject (failure type `safety`) if it:
- imports anything except `numpy`, `numba`, `math`;
- references `open`, `eval`, `exec`, `compile`, `__import__`, `globals`, `locals`, `os`, `sys`, `subprocess`, `socket`, `pickle`, `ctypes`;
- imports or names the reference function or module `agneskernel`;
- does not define a top-level function named `kernel`.

Return a list of human-readable reasons.

### 5.4 Sandbox (`sandbox.py`)

- Write candidate + a small runner script into a fresh temp directory.
- Run with `subprocess.run([sys.executable, "-I", runner.py, ...])`, `timeout` (default 60 s, includes Numba compile), `cwd` = temp dir, minimal env (no API key).
- On Linux, set `resource` limits in `preexec_fn`: address space ~4 GB, CPU time ~120 s.
- Pass inputs/outputs as `.npy` files in the temp dir. Return a result object: `ok`, `failure_type`, `stderr` (truncated), outputs path.

### 5.5 Hidden inputs (`inputs.py`)

Generate a **fresh seed every run** (log it). For each dtype × shape, produce named cases:
`normal`, `large_pos` (values ~1e4 — catches unstable softmax), `large_neg`, `all_equal_rows`, `tiny` (~1e-30), `mixed_sign`, `non_contiguous` (a transposed/sliced view), plus one case containing `inf` and one containing `nan`. For CSR, include an empty row and a fully dense row. For the stencil, include a 3×3 grid and a non-square grid.

### 5.6 Accuracy gate (`gate.py`)

For each case compare candidate `out` with reference `ref`:
- same shape and dtype (fail otherwise),
- NaN positions identical; ±Inf positions identical,
- on finite elements: `max_abs = max|out - ref|`, `rel_l2 = ||out-ref||₂ / max(||ref||₂, tiny)`,
- pass iff `np.allclose(out, ref, rtol, atol, equal_nan=True)`.

Return per-case metrics and an overall verdict plus the worst case. Pure function, fully unit-tested, including tests where a deliberately wrong kernel (e.g. unstable softmax) must fail.

### 5.7 Benchmark (`bench.py`)

- Pin to fixed cores via `os.sched_setaffinity` (Linux; warn and continue elsewhere).
- Set `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` to the same value for baseline and candidate.
- Warm up 5 runs (excludes Numba JIT time), then time 30 runs with `time.perf_counter_ns`; report median, p10, p90.
- Baseline = the NumPy reference (vectorized), **not** a Python loop.
- Run benchmarks in the sandbox process too, on the largest shape.
- If speedup > 50×, set `suspicious=True` and require manual review.

### 5.8 Pipeline (`pipeline.py`)

```
spec -> write(agnes-3.0-flash) -> extract -> safety -> sandbox(run on hidden inputs) -> gate
   if any step fails and round < 3: repair(agnes-2.5-flash) -> back to safety
   if gate passes -> bench -> status = "awaiting_review" (or "rejected_slower" if speedup <= 1.0)
   if 3 repair rounds fail -> status = "rejected"
```

Every attempt (including failures) is saved to SQLite. The pipeline must be runnable with a **fake Agnes client** for offline tests and demo replay.

### 5.9 Run store (`store.py`)

Tables: `runs(id, operator, created_at, seed, machine_info_json, status, final_attempt_id)` and `attempts(id, run_id, round, model, prompt, response, code, failure_type, error, gate_json, bench_json, prompt_tokens, completion_tokens, cost_usd, created_at)`. Plus `reviews(run_id, decision, reviewer, note, created_at)`.

### 5.10 CLI (`cli.py`)

- `python -m agneskernel.cli run softmax [--dtype float32] [--rounds 3]` — prints a `rich` table per attempt: round, model, failure type / pass, max-abs, rel-L2, speedup, tokens, cost.
- `python -m agneskernel.cli replay <run_id>` — replays a saved run without calling the API (demo backup).

### 5.11 Server + UI (`server.py`, templates)

- `POST /runs {operator, dtype}` starts a run in a background task; `GET /runs`, `GET /runs/{id}`.
- `POST /runs/{id}/review {decision: approve|reject, note}`.
- Run page: reference vs candidate diff, per-case accuracy table, benchmark numbers, token/cost totals, and the list of failed attempts with their errors. Approve / Reject buttons.
- The browser never sees the API key.

## 6. Milestones — do them in order, stop after each

**Milestone 1 — Foundations (Day 1).** Repo layout, `config.py`, `.env.example`, `OperatorSpec` + `softmax.yaml` + reference, `inputs.py`, `gate.py` with tests (a correct kernel passes, an unstable softmax fails on `large_pos`, a NaN-mismatch fails). `pytest` green.

**Milestone 2 — Agnes write path (Day 2).** `agnes_client.py` (retries, usage, cost), `prompts.py` write template, `extract.py`, `safety.py` + tests, `sandbox.py` + tests (timeout case, blocked import case). CLI runs one write attempt on softmax and prints gate results.

**Milestone 3 — Repair loop (Day 3).** Repair template, `pipeline.py` loop up to 3 rounds, SQLite store, fake client for offline test `test_pipeline_offline.py` (fake returns a broken kernel first, then a fixed one; assert status and attempt count).

**Milestone 4 — Benchmark + UI (Day 4).** `bench.py` + test, speedup in CLI table, FastAPI server, run page with diff, metrics, approve/reject.

**Milestone 5 — Demo hardening (Day 5).** `replay` command, README with exact commands and machine info, one recorded successful run saved in the DB, error messages friendly enough to show on screen.

**Post-Review-1 (do not start until asked):** CSR SpMM, 2D stencil, C++/OpenMP backend, GitHub Action CI gate, per-operator tolerance policy file.

## 7. Working rules for you (Claude Code)

1. Before each milestone, list the files you will create/change and wait for "go" only if a decision is ambiguous; otherwise proceed.
2. Write tests alongside code. Run `pytest -q` at the end of every milestone and show the output.
3. Never commit `.env`, API keys, or large `.npy` files. Add them to `.gitignore` on Milestone 1.
4. Never fake results. If a benchmark or API call cannot run in your environment, say so and use the fake client — and label any such output as simulated.
5. Never report a speedup for a kernel that did not pass the gate in the same run.
6. Keep functions short and typed. Add a module docstring explaining what the file does in plain English.
7. When you finish a milestone, give a 5-line summary: what works, how to run it, what is stubbed, risks, next step.
8. If a requirement here conflicts with something you discover (e.g. the model ID is wrong, an API field differs), stop and tell us instead of guessing.

## 8. Definition of done for Review 1

- `python -m agneskernel.cli run softmax` completes end to end against the real Agnes API in under 5 minutes.
- At least one saved run shows a failed attempt that was repaired.
- The run page shows: diff, per-case accuracy, speedup vs NumPy, tokens and cost, approve/reject.
- `python -m agneskernel.cli replay <id>` works with no internet.
- `pytest -q` passes.
