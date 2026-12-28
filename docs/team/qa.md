# Questions judges may ask

Short answers to say out loud. Speeds are from an Apple M5 (macOS), 10 threads, unless the Intel laptop is named. Say
"verified within tolerance on the test suite", never "proven".

## The idea

**What does it do, in one sentence?**
It asks Agnes to rewrite slow number-crunching code so it runs faster on the same computer, and keeps the new version only
if it is as accurate as we require, really faster, and approved by a person.

**Why not just ask a chatbot for faster code?**
You would get code, but no evidence. Of the nine kernels Agnes wrote in our sparse-matrix run, we kept one. One of the
others passed every check once and then failed on fresh inputs. The checking is the product.

**Who would use it?**
Anyone who runs the same numerical step many times: model inference on a processor, simulations, data pipelines.

**Doesn't PyTorch or a graphics card solve this?**
Often, for common operations. We help when you are on a processor, or your operation has no fast library version.

**When should I not use one of your kernels?**
On small arrays. Waking ten threads costs more than the work, so NumPy wins, by 10 to 25 times on the tiniest ones. We
measured where that turns: 64-bit GELU wins from 64 × 256 values, 32-bit RMSNorm only at the largest size we time. The board
has the full table, and our loader uses NumPy below that size by itself.

**Do you compare with PyTorch, MKL or similar?**
No. We compare with NumPy, and with SciPy for sparse matrices and pairwise distance. We don't claim to beat tuned libraries.

## Speed

**Isn't this just using more cores?**
Mostly, yes, and we show it. NumPy runs these on one core and we use ten. On one core with 64-bit numbers, the image filter is
5.75×, the stencil 3.49× and GELU 1.53× faster, sparse and LayerNorm are about even (0.96×, 0.97×), and softmax and
RMSNorm are slower (0.59×, 0.66×). On one core with 32-bit numbers, only the image filter (5.44×) and the stencil (3.32×)
are faster.

**Does it work on other computers?**
We tried one: an Intel i5-12450H laptop with Ubuntu on WSL2. The twelve kernels approved by then passed the accuracy
tests there and ten were verified as faster, up to 5.74×. 32-bit softmax was slower than NumPy (0.82×).

**What happened to the twelfth?**
64-bit LayerNorm gave correct answers, but our check for reused answers rejected it: it ran 1.7× slower on new inputs, and the
limit is 1.5×. Its code stores nothing, so we suspect uneven timing on that laptop. We have not confirmed that, and we did not
loosen the limit.

**How do you know the speedup isn't noise?**
The two versions take turns for at least 30 runs each, after a warm-up. We compute a 95% confidence interval and accept only
if all of it is above 1. On 29 December we timed all fourteen again and all fourteen passed.

**Could a kernel cheat the benchmark?**
We tried. One that remembered its last answer showed 41.97×. Another skipped three quarters of its work, but only while it was
being timed, and showed 4.33×. Kernels are now also timed on inputs they have not seen, their answers are checked during the
timing, and speeds above what this machine can reach are rejected.

**Did you measure energy?**
No. This Mac gives us no energy counter to read. The code measures it on Linux machines that have one.

## Accuracy

**How do you decide that it is accurate enough?**
We compute a more precise answer, then measure how far NumPy and the kernel are from it, in units of the last digit. The
kernel's worst error may be at most twice NumPy's. If NumPy's is tiny, we allow for one or two units of rounding.

**Where is that check weaker?**
On large 64-bit inputs. This Mac has no wider number format and exact arithmetic would be too slow, so those get an
ordinary tolerance check against NumPy. The app says so next to the result.

**What are the hidden inputs?**
60 per run for an operator tested on both number types with ten kinds of input: huge, tiny, infinite and missing values,
awkward memory layouts. They come from a random seed Agnes never sees. A kernel that passes faces 12 more fresh sets.

**Does Agnes ever see the test inputs?**
Never the arrays. When a kernel fails, it is told which kind of case failed and the worst wrong value, so it can fix the bug.

**Can a wrong kernel still pass?**
Yes, if it fails rarely enough. Twelve fresh sets catch one that fails 1 set in 6 about 89% of the time, but one that fails
1 in 28 only about 35%. That is why we never say "proven".

**How do you test the tester?**
50 hand-written broken kernels, all caught at the step meant for them. Then 485 automatic small changes to good kernels: 447
rejected, 30 still inside the error limit, and 8 with identical behaviour.

**Did the checks ever miss one?**
Yes. One changed kernel wrote one slot past the end of an array. Its answers were right, so an accuracy test can't see it. We
now also run every kernel on small inputs with index checking, and it is caught. A kernel that does this only on very large
arrays could still get through.

## Agnes

**Which models, and why two?**
`agnes-3.0-flash` writes and `agnes-2.5-flash` repairs. We chose that split for cost and have not yet measured whether
using 3.0 for both would do better.

**How often does it work first time?**
In 36 live runs with one kernel per round, 8 of the 35 that counted passed first time and 25 of 35 passed within three
repairs. Normally we ask for three kernels per round.

**You built a repair memory. Does it help?**
We could not show that it does: 9 of 14 repairs worked without it, 8 of 13 with it. The sample is small, so we report it as
"no evidence of a difference".

**What does a run cost?**
The three pairwise-distance runs cost about $0.003 together, counting the writer model only. We have not confirmed the price
of the repair model.

**What if Agnes is down during the demo?**
We replay a recorded run. The model's replies are recorded; every check and timing runs again live. We can also write new code
with a small model on this laptop. It is weaker: it passed for 4 of our 8 operators, one run each. It is always labelled, and
it gets the same checks, because none of them trusts the writer.

## Security

**You run AI-written code. Is that safe?**
The code is scanned before it runs, and runs in a separate process without our API key. On a Mac the system also blocks our
files, the network and other programs. We tried five attacks: all worked without that protection and all fail with it.

**Did you ever break your own checks?**
Yes, several times, and `SECURITY.md` lists each one. Two examples: Python can read a file in an encoding that hides code from
our scan, and Numba runs a type signature written as text as if it were code. Both got through once. Both are now planted
bugs that our tests must catch.

**And on Linux?**
Weaker: limits on memory and processor time, but nothing from the system to block files or the network. The scan is the main
protection there. `SECURITY.md` lists this first among the known gaps.

**What does the certificate prove?**
That this exact code was approved with this evidence by someone holding our signing key. It does not prove the code is
correct, and the approver's name is typed, not checked.

**What if someone changes a kernel after approval?**
Its fingerprint no longer matches, so it is refused before it runs. GitHub checks this on every push.

## The project

**Did AI write your project too?**
Yes, much of the code was written with Claude, directed by the team. The kernels are written by Agnes. *(Be ready to
explain any file you are asked about.)*

**What was hardest?**
*(Answer from your own experience. One true example: two RMSNorm kernels passed the tests once, then failed on fresh
inputs, so we added the 12 extra sets.)*

**What would you do next?**
Measure on more machines, give Linux the same protection as the Mac, and have someone outside the team attack the checks.
Later, we would like to try proving a small kernel, such as the stencil, in a language like Rattle.

**What is Rattle, and why not use it now?**
A new language from Anthropic in which code must come with a machine-checked proof that it does what it claims. It is an early
research preview, supports only Intel/AMD Linux for now, and its authors say not to use it in production. We test ordinary
Python kernels and measure their speed. We have not tried Rattle yet.
