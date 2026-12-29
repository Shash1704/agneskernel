# AgnesKernel

AgnesKernel asks Agnes AI models to rewrite a slow NumPy operator as a faster Numba kernel
**on the same CPU**, and accepts the rewrite only if it:

1. compiles and runs inside a sandbox,
2. matches the NumPy reference **within stated FP32/FP64 tolerances** on fresh, hidden,
   randomized and edge-case inputs,
3. is actually faster under a fair benchmark,
4. is approved by a person on a review page.

Failed candidates are repaired in a loop: the error (or a summary of how wrong the output
was) goes to a cheaper repair model, up to 3 rounds.

> We never say a kernel is "proven" equivalent. A kernel that passes is **verified within
> tolerance on the test suite**. That wording is used in the code, logs and UI too.

Operators: **row-wise softmax**, **sparse × dense MatMul (CSR)**, a **2D 5-point stencil**,
**LayerNorm**, **RMSNorm**, **GELU** (tanh approximation) and a **3×3 image filter** all have approved, signed kernels.
**Pairwise distance** is ready as a backup for the live round, not yet approved. A new one takes two files, or one
command (`new-op`, below).

**Live snapshot:** https://shash1704.github.io/agneskernel/ is a read-only copy of the UI:
the front page, the results board and the recorded runs in `demo/`. GitHub Pages only serves files, so
nothing runs there: no Agnes calls, no sandbox, no approvals. To use the real thing, run it locally (below).

---

**Read more:** [technical report](docs/team/report.md) · [questions and answers](docs/team/qa.md) ·
[security](SECURITY.md) · [adding to it](EXTENDING.md)

## How it works

```
spec (YAML) ──► write prompt ──► agnes-3.0-flash × 3 ──► extract code block (each kernel)
                                                         │
          ┌──────────────────────────────────────────────┘
          ▼
   safety scan (ast)  ──►  sandbox subprocess  ──►  accuracy gate  ──►  benchmark vs NumPy
   blocked imports/names    python -I, no API key,    60 hidden cases     same process, interleaved,
   fastmath, no `kernel`    timeout, OS limits        NaN/Inf positions   warm-up excluded, + 1-thread run
          │                        │                       │                    │
          └──── any failure ───────┴───────────────────────┴──── not faster ────┘
                         │
                         ▼
        repair prompt ──► agnes-2.5-flash × 3 ──► back to extract   (max 3 repair rounds)
     (best failed kernel + its error + similar past repairs)

   verified + faster ──► status "awaiting_review" ──► human Approve / Reject in the browser
```

Every attempt, including failures, is stored in SQLite (`agneskernel.db`).

### Best-of-N, speed rounds and repair memory (M16)

- **Best of 3.** Each round asks for 3 kernels at once, each prompt with a different emphasis, and checks
  them one at a time. If several are accepted, the fastest is **timed again on fresh inputs and that second
  number is reported**: the highest of several noisy measurements is too high on average.
- **Re-check before review.** One pass through the gate is one draw of hidden inputs. The kernel to be kept must
  also pass the whole accuracy gate on 12 fresh draws (`AGNES_RECHECKS`), or it is sent back for repair and the
  next fastest is tried. We added this after two RMSNorm kernels passed once and then failed 2 of 12 fresh draws.
  **It lowers the risk of a lucky pass; it does not remove it.** 12 draws catch a kernel that fails 1 draw in 6
  about 89% of the time, but one that fails 1 in 28 only about 35%. Tried on those two kernels, it rejected one
  (run 20) and passed the other (run 18, which fails about 3 draws in 84). Reviewer edits get the same re-check. If the time budget runs out first, the run page says how
  many draws were done. The recorded memory experiment below ran without it.
- **Next round.** If none is accepted, the kernel that got furthest through the checks is repaired. If it was
  correct but not faster, the round is a speed round: its timings go back to the model with "make it faster".
- **Repair memory.** Each repair that made progress is stored with its error and code diff. A new failure is
  compared with past ones (TF-IDF cosine similarity, plain NumPy) and up to 3 similar repairs are added to the
  repair prompt. Fixes from runs a reviewer rejected, or checked before the M12 gate, are not used.

```bash
.venv/bin/python -m agneskernel.cli run softmax --candidates 1 --no-memory   # the plain loop
.venv/bin/python -m agneskernel.cli memory --rebuild                         # learn from logged runs, list all
.venv/bin/python -m agneskernel.cli memory-experiment -n 3 --max-rpm 20      # memory off vs on (real API calls)
```

**Does the memory help? We could not show that it does.** 36 real runs on 22 Dec 2026 (6 operators, memory off and
on alternating, one kernel per round, measured on Apple M5 (macOS)):

| | first try (control) | accepted within 3 repairs | repaired, of the runs that needed it |
|---|---|---|---|
| memory off | 4/18 | 13/18 | 9/14 |
| memory on | 4/17 | 12/17 | 8/13 |

Fisher's exact test on the last column gives p = 1.00: no evidence of a difference, and n is too small to rule
out a modest one. One memory-on run is not counted: the laptop went to sleep and its API call failed. The memory
started with 2 past repairs, and 26 of 28 repair prompts contained examples. The runs also show where Agnes
struggles: with one kernel per round, LayerNorm was accepted in 1 of 6 runs and RMSNorm in 1 of 5.

| Failure type | Meaning |
|---|---|
| `syntax` | no code block in the reply, or invalid Python (including replies cut off at the token limit) |
| `safety` | forbidden import or name, `fastmath=True`, or no top-level `kernel` |
| `compile` | import failed or Numba could not compile it |
| `runtime` | raised an error, returned the wrong type, or crashed the process (the signal is explained, e.g. SIGBUS = out-of-bounds access) |
| `timeout` | took longer than 60 s, including the Numba compile |
| `accuracy` | ran, but some hidden case is outside tolerance or has NaN/Inf in different places |
| `slower` | verified within tolerance, but not faster than NumPy |

---

## Setup (macOS or Linux/WSL2)

Needs Python 3.11 or newer.

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt -c constraints.txt
```

```bash
cp .env.example .env
```

Then open `.env` and paste your Agnes key after `AGNES_API_KEY=` (create one at
platform.agnes-ai.com → API Key). `.env` is git-ignored. Never commit it.

## Commands

Run the tests (no network or API key needed):

```bash
.venv/bin/python -m pytest -q
```

Write, check, repair and benchmark a softmax kernel (live API calls; usually under a minute):

```bash
.venv/bin/python -m agneskernel.cli run softmax --show-code
```

Options: `--dtype float32` (repeatable), `--rounds 3`, `--candidates 3`, `--no-memory`, `--threads 4`.

List saved runs:

```bash
.venv/bin/python -m agneskernel.cli runs
```

Replay a saved run **offline**. The recorded model replies are reused, and every check
(safety, sandbox, gate, benchmark) runs again live on this machine:

```bash
.venv/bin/python -m agneskernel.cli replay demo/run_10.json
```

**No internet? Write with a small model on this laptop.** This is an emergency backup, not the product's writer: it runs only
when you pick it, and its kernels are labelled "(local)", never credited to Agnes. All the checks are the same. Set it up once,
while you have internet (4.7 GB, needs [Ollama](https://ollama.com)):

```bash
ollama pull qwen2.5-coder:7b
```

Then, with the Ollama app open:

```bash
.venv/bin/python -m agneskernel.cli run softmax --local
```

In the app, choose **Written by: This laptop**, or press **Use this laptop** when Agnes cannot be reached. On 29 Dec 2026
we ran it once per operator on an Apple M5 (16 GB), with no key and the Agnes address blocked. Softmax, GELU, the stencil and
sparse multiply passed in the first round (1 to 2 minutes each). RMSNorm, LayerNorm, the image filter and pairwise distance
did not pass. For those, replay a recording.

Export a run from the local database to a JSON file you can commit (home-folder paths are stripped):

```bash
.venv/bin/python -m agneskernel.cli export 10
```

Check a kernel you wrote by hand, without the API:

```bash
.venv/bin/python -m agneskernel.cli run softmax --code-file my_kernel.py
```

Start the web UI, then open http://127.0.0.1:8000:

```bash
.venv/bin/uvicorn agneskernel.server:app --port 8000
```

The menu: **Home**, **Runs**, **Board**, **Break it**, **Red team**, **Fleet** and **Proof**, with **New run** beside it.

- **`/`** (**Home**): each approved kernel with its speed and how to use it. **Start** opens
  the form that starts a run.
- **`/proof`** (**Proof**): three facts counted from saved results, with the evidence behind **See details**.
- **`/evidence`** (**See details** on Proof): the race against NumPy/SciPy (all cores or one), one run's kernels and
  why each stopped, a certificate you can try to break, and the red-team results. Every number is read from the
  signed certificates, a recorded run or the saved red-team file.
- **`/dashboard`** (**Runs**): the newest run that is approved or waiting for a decision. Its tabs are **Summary** (accuracy, speed and the Approve /
  Reject decision, with a heat map of every hidden test), **Code** (side by side, changes, or edit before
  approving), **Rounds**, **Details** (every test and timing), **All runs** and **How it works**.
- **`/lab`** (**Break it**): start from a good kernel and damage it with one click, or press **Edit**. The changed
  lines turn red and the page says what is wrong; **Details** names the check that stopped it and the numbers.
  **Fix it** calls the real repair model (up to 3 tries), and each answer goes through the same checks. The steps
  shown while you wait are what the server is doing at that moment. If Agnes cannot be reached, **Show our fix**
  works offline. Nothing here is saved or approved. The public site has this page too, but it cannot run code: it shows real checks
  recorded with `cli lab-record`, for the ready-made breaks only. Record again after changing a break, a check or an
  example kernel, then rebuild the site.
- **`/board`**, **`/redteam`** and **`/fleet`** are described below.

The API key never reaches the browser.

### Results board, savings, model comparison (M11)

`/board` (also `python -m agneskernel.cli board`) shows, for every operator × dtype × source, the
approved kernel, or the newest result where none is approved (a newer failed run is named): Agnes runs and the kernels in `kernels/external/`. A speedup appears only if,
in the same run, the kernel was verified within tolerance, passed the sanity check, and its 95%
confidence interval lies above 1×; otherwise the row says why. Each speedup is shown with its CI,
the kernel's worst ULP error next to NumPy's, its % of the roofline, repair rounds and cost.
Click a column to sort. Below the table: one roofline plot with every verified kernel (points
measured on another machine are left out).

What a speedup is worth is worked out on the command line, not on the page. It uses Amdahl's law: `saving = share × (1 − 1/speedup) × bill`, where `share` is
the part of the compute bill spent in the operator. Share 0.2, speedup 1.5, bill 1,000,000 →
about 66,667 a year. A speedup below 1 is shown as a loss. It assumes the bill scales with
compute time; the energy figure is an estimate from the same fraction, not a measurement.

```bash
.venv/bin/python -m agneskernel.cli savings --bill 1000000 --share 0.2 --speedup 1.5
```

The model comparison asks whether the cheaper repair model is good enough. For each operator it
does N real runs with `agnes-3.0-flash` writing and `agnes-2.5-flash` repairing, and N with
3.0 doing both, alternating the two so a slow API hour hits both alike. It reports the
first-try pass rate, the pass rate within the repair budget, average repair rounds and cost
per run, with n always shown. These runs call the API (each up to 4 requests) and are logged
to `compare_models.db`, so they don't crowd the main run list. The summary goes to
`results/compare_models.json` and appears on `/board`.

```bash
.venv/bin/python -m agneskernel.cli compare-models -n 3 --max-rpm 20
```

Static, read-only snapshot of exported runs (this is what GitHub Pages serves from `docs/`):

```bash
.venv/bin/python -m agneskernel.cli snapshot demo/run_*.json -o docs
```

Rebuild it after changing the templates or exporting a new demo run, then commit `docs/`.

---

### Operators, and adding one (M9)

| Operator | What it computes | The trap the hidden cases are built to catch |
|---|---|---|
| `softmax` | row-wise softmax | no max-subtraction (exp overflows), a max loop that skips a column |
| `spmm_csr` | CSR sparse × dense | empty rows, row-pointer off-by-one, dropped terms |
| `stencil5` | one Jacobi step | boundary overwritten, Gauss-Seidel (reading `out`), off-by-one |
| `layernorm` | `(x − mean) / sqrt(var + 1e-5)`, last axis, no affine | one-pass variance `E[x²] − E[x]²` (rows `1e4 + N(0,1)`), wrong eps, `n − 1` variance |
| `rmsnorm` | `x / sqrt(mean(x²) + 1e-6)`, no weight | eps outside the square root, float32 accumulation |
| `gelu` | `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))` | the erf form instead of tanh (≤ 4.7e-4 apart, ~2,000 float32 ULPs), "fast tanh" approximations |
| `pairdist` | distance between every row of A and every row of B | the dot-product shortcut `a² + b² − 2ab` (useless for close points), float32 squares that overflow or vanish |
| `filter3x3` | blur, sharpen or find edges in an image (3×3 weights, edge pixels repeated) | weights flipped or transposed (invisible with a blur), zeros outside the image (a dark frame), clipping to 0–255 |

The image filter's baseline is whole-array NumPy, the faster of the two usual choices for float32: on this Mac it took
about 9 ms on a 2048×2048 image and `scipy.ndimage.correlate` about 16 ms (float64: 17.5 and 15.6 ms). Our hand-written
example is 20.4× (float32) and 21.0× (float64) faster than NumPy on ten cores, measured on Apple M5 (macOS). It is not an
Agnes kernel. Agnes's own is in run 30 (29 December 2026): all three first tries failed, three repairs passed, and the best is
18.4× (17.4–19.1) for float32 and 18.7× (18.1–19.9) for float64, or 5.4× and 5.8× on one core. It is
approved and signed. We did not compare with OpenCV, which has its own tuned filters.

Each has a planted bug for every trap in `agneskernel/redteam/bugs/`, an example kernel in
`kernels/external/example/` (used for mutation testing), metamorphic relations (LayerNorm:
shift, scale, `LN(−x) = −LN(x)` bit for bit; RMSNorm: scale, sign flip, row order; GELU:
`gelu(x) − gelu(−x) = x`) and an `mpmath` `exact()`, so small float64 cases get an ULP check
on this Mac too. LayerNorm and GELU also define `error_scale`: the mean and `1 + tanh(…)` are
results that cancel, so errors are measured in ULPs of the terms (see `oracle.py`).

A new elementwise or row-wise operator from one NumPy expression of `x`:

```bash
.venv/bin/python -m agneskernel.cli new-op swish --expr "x / (1.0 + np.exp(-x))" --flops 4
.venv/bin/python -m agneskernel.cli run swish
```

`new-op` writes exactly two files, `agneskernel/specs/swish.yaml` and
`agneskernel/operators/swish.py`. It runs the reference on generated cases, checking that
shape and dtype are kept, before it keeps them, and it never overwrites an operator. The
operator then shows up in `run`, the web UI and the board with no other change. It comes
with generic edge cases. Operator-specific cases, relations and `exact()` are left for a
person, and the command says so. A broken spec is explained in plain English, for example
`specs/swish.yaml: unknown key `tolerance`; did you mean `tolerances`?`.

## Demo script

Start the app on throwaway copies, so nothing done on stage can change the real run log or replace a signed kernel:

```bash
.venv/bin/python -m agneskernel.cli demo
```

1. **Proof → See details:** the race. Switch to one core and say plainly that most of the gain is from using every core.
2. **Nine kernels tried, one kept:** pick 1A, which passed every check once and then failed on fresh inputs.
3. **Certificate:** change one character and it is rejected.
4. **New run:** a live run (needs the Agnes API). Or open run #10, which is waiting for a decision,
   and approve it. The app asks for your name and warns that this replaces a faster approved kernel: a good moment
   to show. Confirming signs a new certificate if this laptop has the private key, in the copy only.
   Run #10 is old, so it is re-checked and timed again first: allow half a minute.
5. **If the network or API fails:** replay a recording. The model replies are the recorded ones; every check and
   timing runs again live, with no internet. To show new code being written with no internet, use the
   [backup model](#commands) on softmax, GELU, the stencil or sparse multiply.

```bash
.venv/bin/python -m agneskernel.cli replay demo/run_10.json
```

| Recording | Operator | What happens | About |
|---|---|---|---|
| `run_10` | softmax | runtime → compile → verified (its first kernel used `np.NINF`, removed in NumPy 2.0) | 20 s |
| `run_23` | softmax | two of three first tries accepted | 25 s |
| `run_22` | RMSNorm | repaired in round 1 | 35 s |
| `run_19` | LayerNorm | repaired in round 1 | 35 s |
| `run_25` | stencil | one unsafe kernel blocked, then repaired | 65 s |
| `run_26` | GELU | two of three first tries accepted | 75 s |
| `run_24` | sparse × dense | accurate but too slow, then made faster | 80 s |
| `run_30` | image filter | all three first tries failed (one ran out of time), then all three repairs passed | 155 s |

The first seven matched their recordings on 22–23 Dec 2026, `run_30` on 29 Dec. Since the safety scan was tightened on 23 Dec, `run_22` says
"differs": one kernel that failed to compile is now refused earlier. It ends with the same accepted kernel. `demo/demo.db` holds the same runs; after exporting a new one,
rebuild it:

```bash
.venv/bin/python -m agneskernel.cli demo-db demo/run_*.json
```

### The live round

Stay in `cli demo`: a live run, its approval and its certificate then go to the throwaway copy only.

1. **A judge suggests an operator** that is one NumPy expression of a 2D array. Add it, then restart `cli demo` so it
   appears under **New run**:

```bash
.venv/bin/python -m agneskernel.cli new-op swish --expr "x / (1.0 + np.exp(-x))" --flops 4
```

2. **The suggestion does not fit, or takes too long:** use the backup. **New run → Pairwise distance** (every point's distance to
   every other, the step behind nearest-neighbour search). It is already in the app, with its hidden cases, three
   properties and five planted bugs. Three live runs on 24 Dec 2026 all ended with a kernel for review:

| Run | First try accepted? | Time | float32 | float64 |
|---|---|---|---|---|
| 27 | no, repaired | 104 s | 3.38× | 4.08× |
| 28 | no, repaired | 87 s | 4.07× | 4.09× |
| 29 (after a hint about infinity was added to the notes) | yes | 38 s | 3.65× | 3.24× |

   The baseline is SciPy's `cdist` on one core. On one core these kernels are slower than it (0.70–0.92×), so say that
   the gain comes from using all ten. Music was playing during these runs, so the timings are not final.
3. **No network, or Agnes is down:** replay the recorded run (about 40 seconds):

```bash
.venv/bin/python -m agneskernel.cli replay demo/backup/run_28.json
```

**Be honest about it:** say that the operator, its tests and its hints were prepared in advance and that only the kernel is
written live.

## Approved kernels

Written by Agnes, verified within tolerance on the test suite, approved by a person and signed (22 Dec 2026; the image filter
29 Dec).
Speedups are measured on Apple M5 (macOS), 10 threads, with 95% confidence intervals. The baseline is NumPy, or
SciPy for the sparse kernel, and runs on one core.

| Operator | Run | float32 | float64 | Kernels Agnes wrote in that run |
|---|---|---|---|---|
| Image filter | 30 | 18.41× (17.44–19.09) | 18.72× (18.11–19.93) | 6 |
| GELU | 26 | 6.21× (6.18–6.24) | 9.35× (9.24–9.43) | 3 |
| Stencil | 25 | 5.11× (4.96–5.20) | 5.37× (5.32–5.41) | 6 |
| Sparse matrix multiply | 24 | 3.44× (3.37–3.60) | 4.14× (4.11–4.21) | 9 |
| LayerNorm | 19 | 2.33× (2.29–2.38) | 4.07× (3.97–4.11) | 6 |
| Softmax | 23 | 2.09× (2.07–2.11) | 3.16× (3.04–3.20) | 3 |
| RMSNorm | 22 | 1.58× (1.54–1.60) | 1.68× (1.65–1.69) | 6 |

![Roofline: every approved kernel against this machine's limits](demo/roofline.svg)

The slanted line is what memory bandwidth allows, the flat ones what the processor can compute. Grey is the
NumPy/SciPy baseline, orange the approved kernel, and small hollow points are our own hand-written examples.

Runs 17–26 were 10 live runs: 9 ended with a kernel for review and 1 (run 21, LayerNorm) was rejected. The
reviewer rejected runs 18 and 20 because their kernels failed some fresh hidden inputs. Check the signatures with
`cli verify-cert`; run every kernel again with `cli verify`.

## First runs (Review 1, all live runs, not cherry-picked)

Machine: Apple M5, 10 cores (4 performance + 6 efficiency), macOS 26.4 arm64,
Python 3.11.16, NumPy 2.4.6, Numba 0.68.1.

| Run | Attempts | Path | Speedup (10 thr / 1 thr) | Cost |
|---|---|---|---|---|
| 1 | 1 | verified | not benchmarked\* | $0.000089 |
| 2 | 4 | safety → syntax → syntax → syntax (rejected)\*\* | — | $0.000177 |
| 3 | 1 | verified | not benchmarked\* | $0.000209 |
| 4 | 1 | verified | not benchmarked\* | $0.000159 |
| 5 | 2 | safety → verified | not benchmarked\* | $0.000176 |
| 6 | 1 | verified | not benchmarked\* | $0.000075 |
| 7 | 4 | compile → runtime → compile → compile (rejected) | — | $0.000092 |
| 8 | 1 | verified | not benchmarked\* | $0.000110 |
| 9 | 2 | syntax\*\*\* → verified | 3.69× (1 thr: 0.83×, re-measured later) | $0.000194 |
| 10 | 3 | runtime → compile → verified | 1.69× / 0.28× | $0.000206 |

\* Recorded before the benchmark existed. These runs cannot be approved, only rejected.
\*\* The repair model used its whole 4,096-token default output on reasoning and returned an
empty answer. Fixed by raising the output limit (`AGNES_MAX_OUTPUT_TOKENS=16384`).
\*\*\* The reply's code block was never closed. The extractor now accepts that.

Costs above count the writer model only: the repair model's price is set to 0 in config
until we confirm Agnes's pricing for `agnes-2.5-flash` (set `AGNES_REPAIR_PRICE_*`).

**Read the speedups honestly.** NumPy's softmax runs on one core; the Numba kernels use all
of them (`prange`). At 1 thread, the kernels seen so far are about as fast as NumPy or
slower (0.28×–1.09×). So most of the speedup today comes from parallelism, not better
single-core code. Every benchmark therefore reports both numbers. Approval is decided on
the configured thread count.

## Benchmark fairness

- NumPy (the vectorized reference, not a Python loop) and the kernel run in the **same**
  sandbox process, on the **same** input, at the largest shape (512×4096).
- `OMP_NUM_THREADS` and `NUMBA_NUM_THREADS` are set to the same value for both.
- 5 warm-up calls each (excludes Numba JIT compile), then 30 timed calls each with
  `time.perf_counter_ns`, **interleaved** (NumPy, kernel, NumPy, kernel…), with GC off.
- Median, p10 and p90 are reported. The headline speedup is the slower dtype.
- On Linux the process is pinned to fixed cores (`os.sched_setaffinity`). On macOS
  pinning isn't available, so results say "not pinned".
- Above 50× is flagged **suspicious** and must be checked by hand.
- Only kernels that passed the accuracy gate in the same run are benchmarked.
- Timing noise: at 10 unpinned threads the same kernel measured 1.40×–1.69× across runs.
  On Apple Silicon, `AGNES_BENCH_THREADS=4` (performance cores only) is steadier.

## Accuracy gate

For each hidden case: same shape and dtype; NaN positions identical; +Inf and −Inf positions
identical; then `np.allclose(out, ref, rtol, atol, equal_nan=True)`. Tolerances are
`float32: rtol 1e-5, atol 1e-6` and `float64: rtol 1e-10, atol 1e-12`.

For softmax, the 10 case kinds × 3 shapes × 2 dtypes = 60 cases are: `normal`, `large_pos` (~1e4, catches
softmax without max-subtraction), `large_neg`, `all_equal_rows`, `tiny` (~1e-30),
`mixed_sign`, `non_contiguous` (transposed view), `with_inf`, `with_nan`, `spike` (one value
800 above its row, often in the last column; added after mutation testing). They use a **fresh
seed every run** (logged, so any run can be reproduced). The repair model gets error
metrics (max-abs, rel-L2, worst case and element), never the hidden arrays.

## Certificates and the kernel gate (M14)

Approving a run signs it. For each dtype, `kernels/approved/<operator>/<dtype>/` gets
`kernel.py` (the exact approved code), `result.json` (accuracy and speed, readable) and
`certificate.json`. The certificate holds the SHA-256 of the kernel, hashes of the spec,
the ULP rule, per-case ULP errors, metamorphic results, the seed, the speedup with its
95% CI and p-value, the roofline position, the machine, the Agnes models, who wrote the
kernel (a model, or a named person's edit) and who approved it. It is serialised as
canonical JSON and signed with Ed25519. It says "verified within tolerance on the test
suite", never "proven".

```bash
python -m agneskernel.cli keygen            # once: .keys/private.pem (gitignored), keys/public.pem (committed)
python -m agneskernel.cli certify 10        # sign an approved run (approval in the UI does this itself)
python -m agneskernel.cli verify-cert       # signature + hash of every approved kernel; runs no code
python -m agneskernel.cli verify            # + accuracy gate on fresh inputs + benchmark (no API calls)
python -m agneskernel.cli verify-external   # kernels/external/: same gate and benchmark, no certificate
```

`verify` fails on a bad or missing signature, a hash mismatch, a failed gate on fresh
inputs, or (on the machine the certificate names) a speed drop of more than 15%, measured twice. A kernel
whose certificate does not check out is never executed. CI (`kernel-gate.yml`) runs
`verify-cert` and `verify --no-bench`, because shared runners are too noisy to time. A
one-character change to an approved kernel turns that check red with "hash mismatch".
Older runs are re-checked on fresh inputs when certified, and refused if they no longer
pass.

### Use an approved kernel in your own program

This works in any Python project (3.11 or newer), without a copy of this repo. Install it once:

```bash
pip install https://github.com/Shash1704/agneskernel/archive/main.zip
```

It brings only what the kernels need: no app, no API key and no calls to Agnes. Then:

```python
from agneskernel.library import load

softmax = load("softmax")   # refused if the certificate, the code or the operator's definition does not check out
y = softmax(x)
print(softmax.choose(x))    # ("kernel", "approved, and measured as clearly faster at this size")
```

`load` uses the kernel only where there is evidence for it. For number types without an approved kernel, inputs of a kind we
did not test, and arrays too small to gain, it calls NumPy or SciPy instead. The kernel runs in your program, without the
sandbox.

"Too small" is measured, not guessed. `python -m agneskernel.cli sizes` (about 2 minutes, no API calls) times every approved
kernel on 8 sizes and shows the result on the board. On an Apple M5 (macOS) with 10 threads, 64-bit GELU is clearly faster
from 64 × 256 values, but 32-bit RMSNorm only at 512 × 4096, the largest size we time. On the smallest arrays every kernel
is 4 to 24 times slower than the original, because waking 10 threads costs more than the work.

## Verification fleet (M15)

Teammates' laptops re-check every approved kernel, and `/fleet` shows a kernel × machine table of
pass/fail and speedup with its 95% CI. Speeds are each machine's own; do not compare columns.

```bash
# On the demo laptop: prints both commands below, with this laptop's address and the token
.venv/bin/python -m agneskernel.cli fleet-token
.venv/bin/uvicorn agneskernel.server:app --host 0.0.0.0 --port 8000

# On a teammate's laptop (same Wi-Fi, up-to-date checkout, no API key needed; Windows: inside WSL2)
.venv/bin/python -m agneskernel.cli worker --server http://<lan-ip>:8000 --token=<token> --name "Yash"

# No network: write a file, then load it on the /fleet page
.venv/bin/python -m agneskernel.cli fleet-run --out result.json
```

- **A worker trusts only its own `keys/public.pem`.** It checks the signature and the code's SHA-256
  before running anything. It refuses a kernel if its checkout defines the operator differently.
  Reference and hidden inputs come from its own checkout; only signed kernel code is sent.
- **Serving on the network does not hand over the controls.** Other machines can read pages and use the
  token-protected worker API. Starting, editing, approving and uploading work only on the demo laptop.
- **Limits.** Traffic is plain HTTP, so the token can be read by others on the same network: use one you
  trust. Everyone on it can read the pages. Results are reported by each machine and are not signed.
  Behind a reverse proxy on the same laptop every visitor would look local, so do not put one in front.

### A second machine

On 28 December 2026 an Intel Core i5-12450H laptop (12 threads, Ubuntu on WSL2) re-checked the twelve kernels approved by then with
`fleet-run`. **All twelve passed the accuracy gate. Ten were verified as faster.** The full file is
[results/fleet-i5-12450H.json](results/fleet-i5-12450H.json). Speedups over NumPy (SciPy for sparse) on that laptop, with 95%
intervals:

| Operator | 64-bit | 32-bit |
|---|---|---|
| GELU | 5.74× (5.54–5.96) | 3.23× (3.11–3.50) |
| Stencil | 4.61× (3.60–6.71) | 5.26× (4.90–5.75) |
| Softmax | 2.44× (2.34–2.53) | **not faster**: 0.82× (0.76–0.90) |
| RMSNorm | 2.42× (2.19–2.54) | 1.18× (1.0007–1.35) |
| Sparse matrix multiply | 2.27× (1.98–2.62) | 1.87× (1.77–2.01) |
| LayerNorm | **failed the reuse check**, no speed reported | 2.16× (1.92–2.41) |

- **32-bit softmax** is correct but slower than NumPy there. A kernel that wins on one machine can lose on another.
- **64-bit LayerNorm** gave correct answers but ran 1.7× slower on new inputs than on the repeated one; our limit is 1.5×. Its
  code stores nothing between calls, so we think this is uneven timing on that laptop, but have not confirmed it. The limit
  stays as it is.
- This was one run, not yet repeated.

## Safety model, and its limits

Full list of protections, tests and known gaps: **[SECURITY.md](SECURITY.md)**. In short:

- **Before running:** a scan reads the code and allows only `numpy`, `numba` and `math`, used as `module.name`, without
  their submodules. It blocks file access, `eval`-style functions, private names, classes, changing NumPy, any reference to
  the reference function, `fastmath=True`, and Numba signatures written as text (Numba runs those as code).
- **While running:** a separate `python -I` process with a minimal environment (no API key) and a timeout. On macOS the
  system also blocks your files, the network and other programs. On Linux there are memory and CPU-time limits instead.
- **While testing:** every hidden input is run twice and must give the same answer, and small inputs also run with index
  checking, so a kernel that reads outside an array is rejected even if its answers are right.
- **While timing:** answers are checked during the benchmark too. Speeds this machine cannot reach are rejected, and so are
  kernels that are much slower on inputs they have not seen.
- This is defence in depth for a hackathon, **not** a hardened security boundary (no container or seccomp).

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `AGNES_API_KEY` | — | required for live runs |
| `AGNES_BASE_URL` | `https://apihub.agnes-ai.com/v1` | OpenAI-compatible endpoint |
| `AGNES_WRITER_MODEL` / `AGNES_REPAIR_MODEL` | `agnes-3.0-flash` / `agnes-2.5-flash` | models |
| `AGNES_WRITER_PRICE_IN/OUT` | 0.05 / 0.15 | USD per 1M tokens |
| `AGNES_REPAIR_PRICE_IN/OUT` | 0 / 0 | set once pricing is confirmed |
| `AGNES_MAX_REPAIR_ROUNDS` | 3 | repair rounds after the first write |
| `AGNES_CANDIDATES` | 3 | kernels asked for per round (1–8); up to 3 × 4 = 12 requests per run |
| `AGNES_RECHECKS` | 12 | fresh hidden input sets an accepted kernel must also pass before review (0–50, 0 = off) |
| `AGNES_MEMORY` | 1 | show similar past repairs in repair prompts (0 = off) |
| `AGNES_SANDBOX_TIMEOUT_S` | 60 | per candidate, includes Numba compile |
| `AGNES_MAX_OUTPUT_TOKENS` | 16384 | reasoning models need room to think and answer |
| `AGNES_BENCH_THREADS` | 0 (= all cores) | threads for NumPy and the kernel |
| `AGNES_DB_PATH` | `agneskernel.db` in the repo root | SQLite run log |

Set `AGNES_DEBUG=1` to see full tracebacks instead of one-line error messages.

## Project layout

```
agneskernel/
  config.py        settings from env/.env           spec.py        OperatorSpec (pydantic)
  specs/*.yaml     operator specs                    operators/     NumPy references
  agnes_client.py  API calls, retries, tokens, cost  fake_client.py fake + replay clients (offline)
  local_client.py  backup model on this laptop, no internet
  prompts.py       write + repair templates          extract.py     code block from a reply
  safety.py        AST scan                          sandbox.py     subprocess runner
  inputs.py        hidden test cases                 gate.py        accuracy gate
  bench.py         benchmark harness                 pipeline.py    write → gate → bench → repair loop
  store.py         SQLite run log + export           failures.py    failure-type names
  cli.py           run / runs / replay / export /    server.py      FastAPI app + pages
                   snapshot / new-op / ...           snapshot.py    static read-only site
  fleet/           `worker`, `fleet-run`, /fleet: the same kernels checked on several machines
  memory.py        past repairs, TF-IDF retrieval     memory_experiment.py  memory off vs on
  scaffold.py      `new-op`: an operator from an expression
  library.py       use an approved kernel in your program  sizes.py  from what array size it is faster
  home.py          the front page: numbers from the signed certificates, a run and the red team
  ui.py            highlighter, run flow, heat map    templates/     home.html, run.html, board.html, ...
  static/          theme.css (add-on)
demo/              exported runs (replayable offline) and demo.db, built from them (demo.py)
docs/              generated snapshot served by GitHub Pages
tests/             pytest suite (offline: fake client, fake benchmark where needed)
```

## Known limitations

- **The certified speeds are from one machine**, an Apple M5 (macOS): no core pinning, no sandbox memory/CPU limits, no
  energy reading, and no wider precision, so large float64 cases get a tolerance check only. On Linux, GitHub runs
  the test suite and re-checks the accuracy of every approved kernel, but does not time them.
- Most of the speedup comes from using all cores. On one core, 4 of the 7 approved float64 kernels are slower than
  the original.
- Small arrays do not gain: below a size that differs per kernel, NumPy or SciPy is faster.
- Passing tests is evidence, not proof: a kernel that fails very rarely can still pass every fresh input set.
- Repair-model costs show $0 until its price is configured, so total costs are understated.
- The repair model sometimes spends its whole output limit on reasoning and returns no code (`syntax`).
- Only one other machine has re-checked the kernels, once and offline. 10 of 12 were verified as faster there
  ([results](#a-second-machine)). `compare-models` has not been run.
- Small additions beyond the original plan: `pyyaml` (YAML specs) and `jinja2` (pages);
  extra DB columns `runs.dtypes`, `runs.error`, `attempts.finish_reason` and
  `attempts.reasoning_tokens`.
