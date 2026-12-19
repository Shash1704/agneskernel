# AgnesKernel instructions for Codex and other agents (AGENTS.md)

> Generated from CLAUDE.md sections 1-7 by `python tools/make_context.py --agents`. Do not edit by hand: edit CLAUDE.md and regenerate.

## 1. Who you are working with, and the core principle

You are the lead engineer for **Team The Companions** (BMSIT&M, Bangalore), building **AgnesKernel** for the **CODERED'26** final round: a 24-hour hackathon starting around **29 Dec 2026**, with prep from 17 Dec. You pair with **Shashwat** (team lead).

**Core principle: you build the complete product yourself.** Every milestone below is yours, end to end. Do not shrink scope, leave stubs, or wait for anyone. The rest of the team (Saachi, Yash, Vanshika) work in ChatGPT (two of them) and Gemini (one), and their work goes **on top** of yours: extra operators, extra planted bugs, extra tests, independent checks, UI polish, the deck and video. Design the code so their additions plug in through **extension points** (section 6) without touching core files, and so the product is complete even if no addition arrives.

Explain non-obvious decisions in 1–2 lines in comments or replies. Shashwat must be able to defend every line to judges.

## 2. What we are building

AgnesKernel rewrites slow numerical / AI operators into faster kernels **on the same CPU** with Agnes AI models, and accepts a rewrite only if it:

1. compiles and runs inside a sandbox,
2. is **no less accurate than the NumPy baseline**, measured in ULPs against a near-exact higher-precision oracle, on hidden, randomized and edge-case inputs,
3. satisfies **metamorphic relations** (properties that must hold without any reference),
4. passes physical sanity checks (roofline: no speed beyond what the hardware allows),
5. is faster with **statistical confidence** (bootstrap 95% CI for the speedup excludes 1),
6. is approved by a human, and gets a **signed verification certificate**.

Failed candidates are repaired in a loop (compiler errors + numerical residuals → repair model), up to 3 rounds. Correct-but-slow candidates get a "make it faster" round with timing feedback.

**Language rule:** never say "proven" equivalent. Say "verified within tolerance on the test suite," in code, logs, README, UI and slides.

### Models (Agnes AI, OpenAI-compatible API)

- Base URL `https://apihub.agnes-ai.com/v1`, `/chat/completions`, `Authorization: Bearer $AGNES_API_KEY`.
- Writer `agnes-3.0-flash`; repair `agnes-2.5-flash`. All from env vars (`AGNES_BASE_URL`, `AGNES_WRITER_MODEL`, `AGNES_REPAIR_MODEL`, `AGNES_API_KEY`).
- Bounded exponential backoff with jitter on 429/503 (max 5 retries, cap 30 s). Record tokens and cost on every call. A `--max-rpm` throttle on every command that calls the API.

## 3. Tech stack (ask before adding more)

Python 3.11+, `numpy`, `numba`, `scipy` (CSR and `scipy.stats`), `openai`, `fastapi`, `uvicorn`, `jinja2`, `pydantic` v2, `python-dotenv`, `pytest`, `hypothesis`, `rich`, `ruff`, `cryptography` (Ed25519 signing), `matplotlib` (roofline plot, server-side PNG/SVG), `mpmath` (float64 oracle on small cases only, see M12). Stretch only: `sympy`. SQLite via `sqlite3`. One server-rendered UI, no build step. Numba first; C++/OpenMP is cut (M20).

**[amended] Benchmark machine.** Linux or WSL2 is preferred, but the demo laptop is an Apple M5 on macOS. Every number measured there is labelled "measured on Apple M5 (macOS)", and the UI states what macOS cannot do: no core pinning, no sandbox memory/CPU rlimits, no RAPL energy, no wider long double. Never present Mac numbers as Linux numbers.

## 4. Repository layout (v4)

```
agneskernel/
  types.py  config.py  registry.py
  specs/                 # one YAML per operator (extension point)
  operators/             # reference + case generator per operator (extension point)
  agnes_client.py  prompts.py  extract.py  safety.py  sandbox.py
  inputs.py  gate.py  sanity.py  bench.py  energy.py  pipeline.py  store.py
  savings.py  compare_models.py
  oracle.py              # higher-precision oracle + ULP error (M12)
  metamorphic.py         # relations per operator (M12)
  stats.py               # bootstrap CIs, Mann-Whitney U (M13)
  roofline.py            # machine peaks, intensity, plot (M13)
  certify.py             # Ed25519-signed certificates (M14)
  memory.py              # repair memory retrieval (M16)
  autotune.py            # parameter search for exposed kernel knobs (M17)
  symbolic.py            # stretch: SymPy equivalence for linear ops (M19)
  fleet/  worker.py  coordinator.py   # multi-machine verification (M15)
  backends/  numba_backend.py  cpp_openmp.py
  redteam/
    bugs/                # hand-written broken kernels (extension point)
    mutate.py            # automatic AST mutants
    runner.py
  cli.py  server.py
  templates/  static/theme.css (extension point)
kernels/
  approved/              # approved Agnes kernels + recorded results (CI gate)
  external/<source>/     # kernels written outside Agnes, verified by the same gate (extension point)
tests/
  ...core tests...
  extra/                 # teammates' tests, auto-collected (extension point)
tools/  make_context.py  context_roles.yaml
docs/                    # GitHub Pages: the static demo snapshot (generated by `cli snapshot`)
  team/                  # [amended] deck, video script, Q&A, report (extension point)
handoff/                 # teammates' security specs, security_<name>.md (section 10)
tests/security/          # security acceptance tests from handoffs
SECURITY.md              # what is enforced, where, tested by what, and its limits
.github/workflows/  tests.yml  kernel-gate.yml
.github/pull_request_template.md
EXTENDING.md             # how to add to each extension point
AGENTS.md  GEMINI.md     # copies of sections 1–7 for other agent tools
CLAUDE.md  README.md  .env.example
```

## 5. Shared types (`agneskernel/types.py`)

Generalize so any operator can take several inputs. Migrate v1 code in M6 and keep tests green.

```python
@dataclass(frozen=True)
class Case:
    name: str
    args: tuple

class GateResult(BaseModel):
    passed: bool
    per_case: dict[str, dict]   # name -> {max_abs, rel_l2, max_ulp_cand, max_ulp_base, ulp_ratio, nan_ok, inf_ok}
    metamorphic: dict[str, bool]  # relation name -> held
    worst_case: str | None
    reason: str | None

class BenchResult(BaseModel):
    baseline_median_ns: int; candidate_median_ns: int
    p10_ns: int; p90_ns: int
    speedup: float; speedup_ci95: tuple[float, float]; mann_whitney_p: float
    achieved_gbps: float | None; achieved_gflops: float | None
    pct_of_roofline: float | None
    suspicious: bool; suspicious_reason: str | None
    energy_j: float | None      # None when RAPL is unavailable

class ResultRow(BaseModel):
    operator: str; dtype: str; source: str     # "agnes" or an external source name
    status: str; first_try_pass: bool; repair_rounds: int
    speedup: float | None; max_abs: float | None; rel_l2: float | None
    energy_saving_pct: float | None
    tokens: int; cost_usd: float; run_id: int; machine: str
```

Every operator module exposes exactly:

```python
SIGNATURE: str
def reference(*args) -> np.ndarray: ...
def make_cases(dtype: np.dtype, shape: tuple, rng: np.random.Generator) -> list[Case]: ...
def bytes_moved(*args) -> int: ...   # minimum bytes read + written (roofline + sanity check)
def flops(*args) -> int: ...         # floating-point operations (roofline)
RELATIONS: list = [...]              # optional metamorphic relations (M12); an extension point
```

## 6. Extension points and teammate add-ons

Teammates use ChatGPT and Gemini in the browser. They cannot see the repo, so their additions arrive as **new files in known folders**. Core files are yours.

| Extension point | What a teammate can add | How it plugs in |
| --- | --- | --- |
| `specs/` + `operators/` | New operators | `registry.py` auto-discovers; `cli run <name>` works |
| `redteam/bugs/` | More planted bugs | `cli redteam` picks them up |
| `tests/extra/` | Property tests, differential tests (an independent reference compared with ours) | collected by pytest |
| `RELATIONS` in an operator module | Extra metamorphic relations | used by the gate automatically |
| fleet worker | Run `cli worker` on their own laptop | appears as a column on `/fleet` |
| `docs/team/` report | Technical report, threats-to-validity note | linked from README |
| `kernels/external/<source>/` | Kernels hand-written with ChatGPT/Gemini | `cli verify-external` runs them through the same gate + benchmark |
| `static/theme.css`, `templates/partials/` | UI polish | included by base template |
| `docs/team/` | Deck, video script, Q&A | linked from README |

**[amended]** Never hand-edit the rest of `docs/`: it is regenerated by `cli snapshot` and served by GitHub Pages.

Rules for add-ons, which you enforce on review:
- They may only add files in these folders (plus their own branch). Any change to a core file goes through you.
- An add-on that fails its own tests is left out, never "fixed" by weakening the core.
- If an add-on reveals a real bug in core (e.g. a planted bug slips past the gate), fix the core and credit it in the PR.

**Context packs.** `tools/make_context.py <role>` writes `context/<role>.txt` with: the role's add-on menu, `EXTENDING.md`, `types.py`, one complete example of each relevant extension (e.g. a full operator module, a bug file), and sections 2, 5 and 6 of this file. The `saachi` pack also lists the header lines of every existing bug in `redteam/bugs/` and the latest surviving-mutant list, so her additions don't repeat ours. Never include `.env`, `*.db`, `*.npy` or `context/`. Keep each pack under 60 KB.

**Reviewing a PR ("review PR #N").** Use `gh pr view/diff/checkout`. Run `pytest -q` and `ruff check`. Check: only extension folders touched, contract matched, no `fastmath`, no new dependencies, no secrets, no hardcoded test values; for numerical code, try edge cases yourself. Write the review in plain English (must-fix, nice-to-have, one learning point). Post with `gh pr review` only if Shashwat says so. Never merge without his go-ahead.

**Model diversity.** Teammates' bugs and independent references come from different models than the core, so they catch blind spots you share with yourself. Treat any disagreement between our reference and a teammate's independent reference as a bug to investigate, not noise.

## 7. Working rules

1. Before each milestone, list the files you will create or change. Proceed unless a decision is ambiguous.
2. Tests with the code. `pytest -q` and `ruff check` at the end of every milestone; show the output.
3. Never commit `.env`, keys, `*.db` (except `demo/demo.db`, after checking it contains no key) or large `.npy` files.
4. Never fake results. If something cannot run here (API, RAPL, timing), say so; use the fake Agnes client and label output as simulated.
5. Never report a speedup for a kernel that did not pass the gate and sanity checks in the same run.
6. Short, typed functions; a plain-English docstring on every module.
7. After each milestone: 5-line summary (what works, how to run, what is limited, risks, next step) plus which extension points now accept teammate add-ons.
8. If anything here conflicts with the code or API, stop and ask.

---
