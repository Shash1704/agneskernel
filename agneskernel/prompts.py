"""Prompt templates sent to the Agnes models.

Plain f-strings on purpose: the team should be able to read and tweak the wording
without learning a templating library. Each builder returns OpenAI-style chat messages.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from agneskernel.failures import FailureType
from agneskernel.spec import OperatorSpec

if TYPE_CHECKING:
    from agneskernel.bench import BenchResult

ERROR_LIMIT = 2000

SYSTEM_PROMPT = (
    "You are an expert in high-performance numerical Python. You write Numba kernels "
    "that are numerically faithful to a reference implementation and faster than it on a CPU. "
    "You reply with exactly one ```python code block and nothing else of importance."
)

RULES = """\
Rules (a violation means the kernel is rejected):
1. Return exactly ONE ```python code block that defines a top-level function with the signature:
   {signature}
2. You may import only `numpy`, `numba` and `math`. No submodules except `np.linalg`, no private names, and never
   assign to an attribute of a module. No classes. Give `@njit` only plain options such as `parallel=True`: no type
   signature.
3. Do NOT import or call the reference implementation or anything from `agneskernel`.
   Do NOT read or write files, use the network, use global caches, or special-case
   particular input values or shapes.
4. Do NOT use `fastmath=True` (it breaks NaN/Inf handling and accuracy).
5. Keep numerical stability exactly as the reference does (see the operator notes).
6. The output must have the SAME shape and dtype as the reference output, and NaN/Inf must
   appear in exactly the same positions as the reference would produce. Return a NEW array:
   never modify an input in place and never return an input (or a view of one). The same input must give the
   same answer every time: write every element of the result, and never let two `prange` iterations write to
   the same element. Every index must stay inside its array: Numba does not check this, but we do.
7. Inputs may be non-contiguous (e.g. a transposed view). Handle them correctly.
8. Aim for speed: fuse loops, read memory contiguously, and use `@njit(parallel=True)` with
   `prange` over independent rows where safe. Avoid allocating temporaries in inner loops.
"""


def operator_notes(spec: OperatorSpec) -> str:
    """The spec's operator-specific guidance (e.g. how CSR is laid out), or nothing."""
    return f"\nOperator notes:\n{spec.notes.rstrip()}\n" if spec.notes.strip() else ""


def relation_list(spec: OperatorSpec) -> str:
    """The operator's metamorphic relations, in words, for the prompt."""
    from agneskernel.registry import get_operator

    try:
        rels = get_operator(spec.name).relations
    except Exception:  # a spec without a module: nothing to list
        rels = []
    return "; ".join(r.description for r in rels) or "none declared"


def write_messages(spec: OperatorSpec, dtypes: list[str]) -> list[dict[str, str]]:
    """First attempt: ask the writer model for a fast Numba kernel matching the reference."""
    tol_lines = "\n".join(
        f"  - {d}: rtol={spec.tolerance_for(d).rtol:g}, atol={spec.tolerance_for(d).atol:g}"
        for d in dtypes
    )
    user = f"""\
Rewrite this operator (reference: {spec.baseline}) as a faster Numba kernel for CPU.

Operator: {spec.name}
Description: {spec.description}
Target backend: Numba (@njit)
Input dtypes: {", ".join(dtypes)}
Shapes it will be tested on ({", ".join(spec.shape_names)}) include: {spec.shapes}
How accuracy is judged, on hidden randomized and edge-case inputs (very large/small values,
+/-inf, nan, constant rows, non-contiguous arrays):
  - Both your output and the reference's are compared with a higher-precision answer. Your worst
    error, in ULPs, must be at most {spec.ulp_k:g} x the reference's own worst error (counted as at
    least {spec.ulp_floor:g} ULP). NumPy sums with pairwise summation, so a long sum accumulated one
    term at a time usually FAILS. float32: accumulate in float64 and round once at the end.
    float64: use compensated (Kahan) summation, which Numba keeps without fastmath.
  - Properties must hold, e.g. {relation_list(spec)}.
  - Where no higher-precision answer exists, np.allclose against the reference at:
{tol_lines}
{operator_notes(spec)}
Reference implementation:
```python
{spec.reference_source().rstrip()}
```

{RULES.format(signature=spec.signature)}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# One-line nudges per failure type. Short on purpose: the error text carries the detail.
REPAIR_HINTS: dict[str, str] = {
    "syntax": "Your reply could not be parsed. Return exactly one ```python block with valid Python.",
    "compile": "The code failed to import or Numba failed to compile it. Use only functions that "
               "exist in numpy/numba/math and that Numba supports in nopython mode.",
    "runtime": "The kernel raised an error, returned the wrong type, used an index outside an array, or gave "
               "different answers for the same input.",
    "timeout": "The kernel (including Numba compilation) took too long. Remove infinite loops and "
               "keep the code simple enough to compile quickly.",
    "safety": "The code broke a safety rule. Remove the forbidden imports/names listed below.",
    "accuracy": "The kernel ran but is less accurate than the reference on some hidden inputs, or "
                "breaks a property that must hold. Check numerical stability, NaN/Inf propagation, "
                "dtype, and accumulate long float32 sums in float64.",
    "sanity": "The kernel's speed cannot be trusted: it does not compute the full result on every call while it "
              "is being timed (e.g. it reuses a result from a previous call, or skips elements). "
              "Compute everything on every call; keep no state between calls.",
    "slower": "The kernel is verified within tolerance but is not faster than the reference "
              "(or the speedup is within timing noise). "
              "Make it faster without changing its results.",
}


# Best-of-N (M16): the same request N times gives N near-copies (temperature 0.2), so each
# candidate gets a different emphasis. Candidate 0 is always the plain prompt.
STYLES = (
    "",
    "Emphasis for this version: correctness first. Plain explicit loops, the reference's exact order of "
    "operations, and special care for NaN, infinities, very large values and non-contiguous inputs.",
    "Emphasis for this version: speed first, at full accuracy. One fused pass over the data where possible, "
    "scalars instead of temporary arrays, several independent accumulators so the CPU can vectorize, and "
    "`prange` only over the outermost loop.",
)


def with_style(messages: list[dict[str, str]], candidate: int) -> list[dict[str, str]]:
    style = STYLES[candidate % len(STYLES)]
    if not style:
        return messages
    return [*messages[:-1], {**messages[-1], "content": f"{messages[-1]['content']}\n{style}\n"}]


def timing_details(bench: BenchResult) -> str:
    """Speed round: what was measured, and what the numbers suggest changing."""
    lines = [bench.describe()]
    single = bench.per_dtype_single()
    for c in bench.cases:
        if c.candidate_roof:
            lines.append(f"{c.dtype}: the kernel reaches {c.candidate_roof.pct_of_roofline:.0f}% of what this "
                         "machine's memory bandwidth and compute peak allow for this operator.")
        one = single.get(c.dtype)
        if one and bench.threads and bench.threads > 1:
            gain = c.speedup / one
            if gain < 1.2:
                lines.append(f"{c.dtype}: {bench.threads} threads are only {gain:.1f}x as fast as one, so thread "
                             "start-up or memory traffic dominates. Do more work per parallel task, or go serial.")
    return "\n".join(lines)


def scrub_paths(text: str) -> str:
    """Remove local machine details (home folder, sandbox temp dir) before text leaves the
    machine. The model needs the error message, not our username or folder layout."""
    text = re.sub(r"[^\s\"']*agneskernel_[A-Za-z0-9_]+/", "<sandbox>/", text)
    return text.replace(str(Path.home()), "~")


def truncate(text: str, limit: int = ERROR_LIMIT) -> str:
    """Keep the end: tracebacks put the actual error message last."""
    return text if len(text) <= limit else "...[truncated]...\n" + text[-limit:]


def repair_messages(
    spec: OperatorSpec,
    dtypes: list[str],
    previous_code: str,
    failure_type: FailureType,
    error: str,
    memories: str = "",
) -> list[dict[str, str]]:
    """Repair round: show the previous attempt, what went wrong, and ask for a fixed kernel.

    For accuracy failures `error` is the residual summary (max-abs, rel-L2, worst case
    name, worst element index/value). The hidden test arrays themselves are never sent.
    A `slower` failure is a speed round: `error` holds the timings. `memories` are similar past
    repairs (memory.as_prompt), or "".
    """
    goal = ("This kernel is already accurate enough. Make it faster, keep whatever makes it accurate, and return "
            "the complete kernel." if failure_type == "slower" else
            "Fix the problem and return the complete corrected kernel.")
    user = f"""\
Your previous Numba kernel for the operator `{spec.name}` was rejected.

Failure type: {failure_type}
What this means: {REPAIR_HINTS[failure_type]}

Details:
{truncate(scrub_paths(error))}

Previous code:
```python
{truncate(previous_code, 6000).rstrip()}
```

Reference implementation (the ground truth, dtypes: {", ".join(dtypes)}):
```python
{spec.reference_source().rstrip()}
```
{operator_notes(spec)}
{memories}
{goal}

{RULES.format(signature=spec.signature)}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
