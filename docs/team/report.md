# AgnesKernel: technical report

Team The Companions (Shashwat Prakash, Saachi Shetty, Yash Mishra, Vanshika Lochan), CODERED'26, Agnes AI track.
25 December 2026, updated 28 December with results from a second machine.

## Summary

AgnesKernel asks Agnes AI models to rewrite slow numerical operators as faster Numba kernels for the same processor. A
rewrite is accepted only if it is verified within tolerance on hidden inputs, faster with statistical confidence, and
approved by a person. Seven operators have approved kernels, 1.58× to 18.72× faster than NumPy or SciPy on an Apple M5
with 10 threads. **For most of them the gain comes from using every core**; the image filter and the stencil are also clearly
faster on one. On a second laptop with an Intel processor, the first twelve kernels (six operators, two number types) passed
the accuracy checks and ten were verified as faster. The image filter has not been tested there yet.

## Method

1. **Writing.** `agnes-3.0-flash` writes three kernels per round. If none is accepted, the best one and its error go to
   `agnes-2.5-flash`, for up to three repair rounds.
2. **Isolation.** The code is scanned before it runs, then runs in a separate process with no API key. On macOS the system
   also blocks personal files, the network and other programs.
3. **Accuracy.** Outputs are compared with a more precise answer. The kernel's worst error may be at most twice the
   reference's, counted as at least 1 or 2 units in the last place. Properties such as "double the input, double the
   output" are checked too. Every input is run twice and must give the same answer, and small inputs also run with index
   checking. A kernel that passes is tested on 12 more fresh input sets.
4. **Speed.** Kernel and reference alternate for at least 30 runs each. The speedup is the ratio of medians with a 95%
   bootstrap interval, and all of it must be above 1. Impossible speeds, wrong answers during the timing, and kernels that
   slow down on new inputs are rejected.
5. **Approval.** A person reads, edits, approves or rejects. Approved kernels get an Ed25519-signed certificate, and GitHub
   re-tests them on every push to `main` and every pull request.

## Results

Speedup over NumPy (SciPy for sparse), Apple M5 (macOS), with 95% intervals. "One core" limits the kernel to one thread.

| Operator | 64-bit, 10 threads | 64-bit, one core | 32-bit, 10 threads | 32-bit, one core |
|---|---|---|---|---|
| Image filter | 18.72× (18.11–19.93) | 5.75× | 18.41× (17.44–19.09) | 5.44× |
| GELU | 9.35× (9.24–9.43) | 1.53× | 6.21× (6.18–6.24) | 1.00× |
| Stencil | 5.37× (5.32–5.41) | 3.49× | 5.11× (4.96–5.20) | 3.32× |
| Sparse matrix multiply | 4.14× (4.11–4.21) | 0.96× | 3.44× (3.37–3.60) | 0.92× |
| LayerNorm | 4.07× (3.97–4.11) | 0.97× | 2.33× (2.29–2.38) | 0.53× |
| Softmax | 3.16× (3.04–3.20) | 0.59× | 2.09× (2.07–2.11) | 0.43× |
| RMSNorm | 1.68× (1.65–1.69) | 0.66× | 1.58× (1.54–1.60) | 0.40× |

All fourteen kernels passed again on 29 December, each within 15% of its certified speed. Most were a little slower than
certified that day; the largest drop was GELU 64-bit, 7.97× against 9.35×.

The image filter's gain is large partly because its baseline is weak: NumPy passes over the whole image once for each of the
nine weights, the kernel only once. We have not compared it with a tuned image library such as OpenCV.

**Small arrays.** The speeds above are for large arrays. We also timed each kernel on eight sizes. On the smallest, all
fourteen are 4 to 24 times slower than the original, because waking 10 threads costs more than the work. This table shows
the size from which each is faster, with the whole interval above 1:

| Operator | 64-bit from | 32-bit from |
|---|---|---|
| Image filter | 128 × 128 | 256 × 256 |
| GELU | 64 × 256 | 64 × 256 |
| Stencil | 256 × 256 | 512 × 512 |
| Softmax | 128 × 1024 | 128 × 1024 |
| LayerNorm | 128 × 1024 | 256 × 2048 |
| RMSNorm | 256 × 2048 | 512 × 4096 |
| Sparse matrix multiply | 1024 × 2048 × 32 | 1024 × 2048 × 32 |

The loader in `agneskernel.library` uses these sizes: below them it calls NumPy or SciPy.

**A second machine.** On 28 December an Intel Core i5-12450H laptop (12 threads, Ubuntu on WSL2) re-checked the twelve kernels approved by then
once. All twelve passed the accuracy gate. Speedups on that laptop, with 95% intervals:

| Operator | 64-bit | 32-bit |
|---|---|---|
| GELU | 5.74× (5.54–5.96) | 3.23× (3.11–3.50) |
| Stencil | 4.61× (3.60–6.71) | 5.26× (4.90–5.75) |
| Softmax | 2.44× (2.34–2.53) | **not faster**: 0.82× (0.76–0.90) |
| RMSNorm | 2.42× (2.19–2.54) | 1.18× (1.0007–1.35) |
| Sparse matrix multiply | 2.27× (1.98–2.62) | 1.87× (1.77–2.01) |
| LayerNorm | **failed the reuse check**, no speed reported | 2.16× (1.92–2.41) |

Softmax in 32-bit is correct but slower than NumPy there. LayerNorm in 64-bit gave correct answers but ran 1.7× slower on new
inputs than on the repeated one, above our limit of 1.5×, so it was rejected. Its code stores nothing between calls; we suspect
uneven timing but have not confirmed it.

**Testing the checks.** All 50 hand-written broken kernels are caught at the step meant for them. Of 485 automatic changes
to good kernels, 447 are rejected, 30 stay inside the error limit and 8 behave identically. An earlier version missed one
that wrote past the end of an array; index checking now catches it.

**Repair memory.** In 36 live runs (one lost to a network failure), repairs worked 9 of 14 times without the memory and 8 of
13 with it (Fisher's exact test, p = 1.00). We have no evidence that it helps.

## What could make these results wrong

- **Two machines.** The certified speeds are from one laptop, with no control over which core runs what. The one other machine
  ran once, and two of the twelve kernels did not pass there. Other machines will differ again.
- **One input per benchmark.** The headline speeds are for one large array per operator. Small arrays lose, as shown above.
- **The baseline.** NumPy and SciPy run these operators on one core. We have not compared with PyTorch or tuned libraries.
- **Hidden inputs are samples.** A kernel that fails 1 input set in 28 passes all 12 fresh sets about 65% of the time.
- **Large 64-bit inputs** get only a tolerance check against the reference on this machine, not the stricter one.
- **Shared blind spots.** The references, checks, planted bugs and security review were mostly written with the same AI
  assistant. Tests against SciPy, `math.dist` and exact arithmetic reduce this risk but do not remove it.
- **Index errors on large arrays.** Index checking runs on inputs of up to 70,000 values. A kernel that leaves its arrays
  only on larger ones, and still returns right answers, would be accepted.
- **Selection.** The table shows approved kernels. In ten live runs (17 to 26), one produced nothing to review and we
  rejected two more.

## What comes next

- **More machines**, and a repeat of the Intel run.
- **Linux protection** equal to the Mac's, for example with a container.
- **An outside review** of the checks.
- **Proof for small kernels.** Our tests are evidence, not proof. [Rattle](https://github.com/anthropics/rattle), a research
  preview from Anthropic, requires code to come with a machine-checked proof. We would start with the stencil, the simplest of
  our operators, and keep measuring speed as we do now. We have not tried it. Today it supports only x86-64 Linux, and its
  authors advise against production use.

## Repeat it

```bash
python -m agneskernel.cli verify
python -m agneskernel.cli redteam
python -m agneskernel.cli replay demo/run_10.json
```

None of these needs the Agnes API. More in the [README](../../README.md) and [SECURITY.md](../../SECURITY.md).
