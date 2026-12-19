"""Prompt templates sent to the Agnes models.

Plain f-strings on purpose: the team should be able to read and tweak the wording
without learning a templating library. Each builder returns OpenAI-style chat messages.
"""

from __future__ import annotations

import re
from pathlib import Path

from agneskernel.failures import FailureType
from agneskernel.spec import OperatorSpec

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
2. You may import only `numpy`, `numba` and `math`.
3. Do NOT import or call the reference implementation or anything from `agneskernel`.
   Do NOT read or write files, use the network, use global caches, or special-case
   particular input values or shapes.
4. Do NOT use `fastmath=True` (it breaks NaN/Inf handling and accuracy).
5. Keep numerical stability exactly as the reference does (see the operator notes).
6. The output must have the SAME shape and dtype as the reference output, and NaN/Inf must
   appear in exactly the same positions as the reference would produce.
7. Inputs may be non-contiguous (e.g. a transposed view). Handle them correctly.
8. Aim for speed: fuse loops, read memory contiguously, and use `@njit(parallel=True)` with
   `prange` over independent rows where safe. Avoid allocating temporaries in inner loops.
"""


def operator_notes(spec: OperatorSpec) -> str:
    """The spec's operator-specific guidance (e.g. how CSR is laid out), or nothing."""
    return f"\nOperator notes:\n{spec.notes.rstrip()}\n" if spec.notes.strip() else ""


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
Your output is compared to the reference element-wise with np.allclose at these tolerances:
{tol_lines}
It is tested on hidden randomized and edge-case inputs (very large/small values, +/-inf, nan,
constant rows, non-contiguous arrays).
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
    "runtime": "The kernel raised an error or returned the wrong type while running.",
    "timeout": "The kernel (including Numba compilation) took too long. Remove infinite loops and "
               "keep the code simple enough to compile quickly.",
    "safety": "The code broke a safety rule. Remove the forbidden imports/names listed below.",
    "accuracy": "The kernel ran but its output does not match the reference within tolerance on "
                "some hidden inputs. Check numerical stability, NaN/Inf propagation and dtype.",
    "slower": "The kernel is verified within tolerance but is not faster than the reference. "
              "Make it faster without changing its results.",
}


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
) -> list[dict[str, str]]:
    """Repair round: show the previous attempt, what went wrong, and ask for a fixed kernel.

    For accuracy failures `error` is the residual summary (max-abs, rel-L2, worst case
    name, worst element index/value). The hidden test arrays themselves are never sent.
    """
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
Fix the problem and return the complete corrected kernel.

{RULES.format(signature=spec.signature)}"""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
