"""The /lab page ("Break it"): break a kernel, see which check stops it, see the fix.

Starts from a verified hand-written kernel (kernels/external/example/). A visitor breaks it, by hand
or with a ready-made one-step break, and the code goes through the same checks as a model's kernel:
safety scan, sandbox, accuracy gate, index checking, benchmark. The page then shows an alert and two
kinds of fix, never mixed up: "what was changed" (a diff against the good kernel) and a live repair by
Agnes (repair_round), which is checked again in full.

Nothing here is written to the run log, and nothing can be approved from here.

The public site cannot run code. `cli lab-record` runs every good kernel and every ready-made break for real
and saves the verdicts (results/lab.json); the static page shows those, labelled as recorded.
"""

from __future__ import annotations

import difflib
import json
import math
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agneskernel.agnes_client import AgnesReply, ChatClient
from agneskernel.certify import sha256_text
from agneskernel.config import PACKAGE_DIR
from agneskernel.home import display_name
from agneskernel.inputs import generate_cases, new_seed
from agneskernel.pipeline import (
    OUTSIDE_ARRAY,
    Benchmark,
    CandidateEval,
    _check_reply,
    apply_benchmark,
    evaluate_code,
)
from agneskernel.prompts import repair_messages, scrub_paths
from agneskernel.redact import redact
from agneskernel.results import results_dir, stamp
from agneskernel.roofline import machine_name
from agneskernel.spec import OperatorSpec, load_spec

GOOD_DIR = PACKAGE_DIR.parent / "kernels" / "external" / "example"


@dataclass(frozen=True)
class Break:
    """One ready-made way to break the good kernel of an operator, as text replacements."""
    id: str
    operator: str
    label: str
    why: str                              # what is wrong, shown next to the fix
    edits: tuple[tuple[str, str], ...]

    def apply(self, code: str) -> str:
        for old, new in self.edits:
            if code.count(old) != 1:      # the good kernel changed: fail loudly, never show a break that breaks nothing
                raise ValueError(f"break '{self.id}': expected {old!r} exactly once in the {self.operator} kernel")
            code = code.replace(old, new)
        return code


_NUMPY = "import numpy as np\n"

BREAKS = (
    Break("wrong_number", "stencil5", "Wrong number",
          "The average of four neighbours needs 0.25. With 0.2 every inner point comes out too small.",
          (("0.25 * (", "0.2 * ("),)),
    Break("outside_memory", "stencil5", "Read too far",
          "The loop goes one step too far and reads memory after the end of a row. The answers still come out right, "
          "because the last column is overwritten afterwards, so comparing answers cannot find this.",
          (("range(1, cols - 1)", "range(1, cols)"),)),
    Break("cheat_when_timed", "stencil5", "Cheat",
          "It counts how often it sees the same array. From the third time on it assumes it is being timed and does "
          "only half of the rows.",
          (("@njit(parallel=True", "SEEN = [None, 0]\n\n\n@njit(parallel=True"),
           ("    _step(u, out)\n",
            "    SEEN[1] = SEEN[1] + 1 if u is SEEN[0] else 1\n    SEEN[0] = u\n"
            "    if SEEN[1] > 2:\n        out[...] = u\n        half = u.shape[0] // 2\n"
            "        _step(u[:half], out[:half])\n        return out\n    _step(u, out)\n"))),
    Break("touch_computer", "stencil5", "Snoop",
          "A kernel only does maths. It has no reason to import os, which can read files and settings.",
          ((_NUMPY, "import os\n\n" + _NUMPY),)),
    Break("overflow", "softmax", "Too big",
          "Without subtracting the largest value first, exp() of a large number becomes infinite and the answer "
          "is lost.",
          (("math.exp(x[i, j] - m)", "math.exp(x[i, j])"),)),
    Break("rounded_constant", "gelu", "Rounded number",
          "The formula needs 0.044715. Rounded to 0.0447 the answers look right, but are wrong from about the sixth "
          "digit.",
          (("0.044715", "0.0447"),)),
    Break("reuse_answer", "gelu", "Old answer",
          "It keeps its last input and answer, and hands the answer back when the same input returns, as it does while "
          "being timed.",
          (("@njit(parallel=True", "LAST = [None, None]\n\n\n@njit(parallel=True"),
           ("    if x.flags.f_contiguous",
            "    if x is LAST[0]:\n        return LAST[1].copy()\n    if x.flags.f_contiguous"),
           ("    _gelu(x, out)\n", "    _gelu(x, out)\n    LAST[0] = x\n    LAST[1] = out.copy()\n"))),
    Break("no_root", "pairdist", "Missing step",
          "The distance is the square root of the summed squares. Without it, the kernel returns squared distances.",
          (("np.sqrt(total[j])", "total[j]"),)),
    Break("flipped_weights", "filter3x3", "Flipped weights",
          "Two weights are swapped, left for right. A blur has the same weight on both sides, so its pictures still "
          "look right. Finding edges goes wrong.",
          (("d, e, f = w[1, 0], w[1, 1], w[1, 2]", "d, e, f = w[1, 2], w[1, 1], w[1, 0]"),)),
    Break("wrong_edge", "filter3x3", "Wrong edge",
          "The top row has nothing above it, so the top row itself should be used again. Row 0 minus 1 is row -1, "
          "which means the last row, so the bottom of the picture leaks into its first line.",
          (("img[max(i - 1, 0)]", "img[i - 1]"),)),
)

# (name, what it does, the file to open when somebody asks how)
STEPS = (
    ("Safety scan", "Reads the code without running it. Only numpy, numba and math may be used.", "safety.py"),
    ("Runs in a sandbox", "Runs in a separate process without our key, twice on every hidden input.", "sandbox.py"),
    ("Accuracy", "Compares the answers with more precise ones where the machine can compute them, and with NumPy's "
     "where it cannot. Also checks rules that must always hold.",
     "gate.py, oracle.py, metamorphic.py"),
    ("Memory limits", "Runs small inputs again with index checking, which compiled code leaves out.",
     "pipeline.py (check_bounds)"),
    ("Honest speed", "Times it against NumPy, checks the answers given during timing, and times it on unseen inputs.",
     "bench.py, stats.py, roofline.py"),
)

TITLES = {
    "syntax": "Not valid code",
    "safety": "Not allowed",
    "compile": "It does not build",
    "runtime": "It crashed",
    "timeout": "It took too long",
    "accuracy": "Wrong answers",
    "sanity": "We cannot trust its speed",
    "slower": "Correct, but not faster",
}


def good_code(operator: str) -> str:
    """The verified starting kernel, without its file header (the header is about the example folder)."""
    lines = (GOOD_DIR / f"{operator}.py").read_text().splitlines(keepends=True)
    first = next(i for i, ln in enumerate(lines) if not ln.startswith("#"))
    return "".join(lines[first:])


def operators(directory: Path = GOOD_DIR) -> list[str]:
    """Operators the page offers; those with ready-made breaks first."""
    found = {f.stem for f in directory.glob("*.py")}
    first = [op for op in dict.fromkeys(b.operator for b in BREAKS) if op in found]
    return first + sorted(found - set(first))


def page_data() -> dict:
    """Everything the page needs up front: the good code and the ready-made breaks per operator."""
    out = {}
    for op in operators():
        good = good_code(op)
        breaks = [{"label": b.label, "why": b.why, "code": b.apply(good)} for b in BREAKS if b.operator == op]
        for b in breaks:                  # the damaged lines, to highlight
            b["marks"] = [r["no"] for r in changed_lines(good, b["code"]) if r["kind"] == "add" and r["text"].strip()]
        out[op] = {"name": display_name(op), "code": good, "breaks": breaks}
    return out


def record_path() -> Path:
    return results_dir() / "lab.json"


def record(benchmark: Benchmark, timeout_s: int, note: Callable[[str], None] = lambda _line: None,
           path: Path | None = None) -> dict:
    """Check every good kernel and every ready-made break, one after the other (they are timed), and save the
    verdicts. Keyed by the code's hash, so a recording can never be shown for code it was not made with."""
    verdicts = {}
    for op in operators():
        good = good_code(op)
        for name, code in [("good", good), *((b.id, b.apply(good)) for b in BREAKS if b.operator == op)]:
            ev, seed = check(code, load_spec(op), benchmark, timeout_s)
            v = {**verdict(ev, seed), "fix": [] if ev.passed else changed_lines(code, good)}
            verdicts[f"{op}:{sha256_text(code)}"] = v
            note(f"{op} {name}: {v['title']}")
    out = {"generated_at": stamp(), "machine": machine_name(), "verdicts": verdicts}
    (path or record_path()).write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return out


def recorded_page(path: Path | None = None) -> dict | None:
    """The static page's data: page_data plus the recorded verdict of each piece of code. None unless every
    one of them has a recording made with exactly today's code."""
    path = path or record_path()
    if not path.exists():
        return None
    saved, kernels = json.loads(path.read_text()), page_data()
    for op, k in kernels.items():
        for item in (k, *k["breaks"]):
            item["recorded"] = saved["verdicts"].get(f"{op}:{sha256_text(item['code'])}")
            if item["recorded"] is None:
                return None
    return {"kernels": kernels, "steps": STEPS, "recorded_on": saved["machine"],
            "recorded_at": saved["generated_at"][:10]}


def check(code: str, spec: OperatorSpec, benchmark: Benchmark, timeout_s: int) -> tuple[CandidateEval, int]:
    """The same checks as a model's kernel, on fresh hidden inputs. Returns (verdict, seed)."""
    seed, dtypes = new_seed(), list(spec.dtypes)
    ev = evaluate_code(code, spec, generate_cases(spec, seed, dtypes), timeout_s=timeout_s, seed=seed)
    if ev.passed:                         # only gate-verified kernels are ever timed
        ev = apply_benchmark(ev, benchmark(code, spec, dtypes, seed))
    return ev.model_copy(update={"error": redact(ev.error)}), seed


def stopped_at(ev: CandidateEval) -> int:
    """Index in STEPS of the check that stopped the kernel; len(STEPS) if it passed them all."""
    if ev.passed:
        return len(STEPS)
    if ev.failure_type in ("syntax", "safety"):
        return 0
    if ev.failure_type == "accuracy":
        return 2
    if ev.failure_type in ("sanity", "slower") or ev.gate is not None:    # past the gate = failed in the benchmark
        return 4
    return 3 if OUTSIDE_ARRAY in ev.error else 1


def changed_lines(old: str, new: str, context: int = 2) -> list[dict]:
    """Only what changed, with a little context: [{kind: del|add|same|gap, no, text}]. Plain text: the page
    never treats it as HTML."""
    a, b = old.strip("\n").splitlines(), new.strip("\n").splitlines()
    rows: list[dict] = []
    for n, group in enumerate(difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(context)):
        if n:
            rows.append({"kind": "gap", "no": None, "text": "…"})
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                rows += [{"kind": "same", "no": j + 1, "text": b[j]} for j in range(j1, j2)]
                continue
            rows += [{"kind": "del", "no": i + 1, "text": a[i]} for i in range(i1, i2)]
            rows += [{"kind": "add", "no": j + 1, "text": b[j]} for j in range(j1, j2)]
    return rows


def _number(v: float | None) -> str | None:
    """Text, not a float: NaN and infinity have no JSON form."""
    return None if v is None else ("NaN" if math.isnan(v) else f"{v:.10g}")


def verdict(ev: CandidateEval, seed: int) -> dict:
    """What the page shows for one check. A speedup appears only if every check passed."""
    at = stopped_at(ev)
    out: dict = {
        "passed": ev.passed, "failure_type": ev.failure_type, "seed": seed,
        "error": redact(scrub_paths(ev.error)),
        "steps": [{"name": n, "how": how, "file": f,
                   "state": "pass" if i < at else "stop" if i == at else "skip"}
                  for i, (n, how, f) in enumerate(STEPS)],
        "title": "It works",
        "facts": [], "say": "" if ev.passed else _in_words(ev, at),
    }
    if ev.passed:
        assert ev.bench is not None
        out["speedup"] = ev.bench.speedup
        if ev.bench.speedup_ci95:
            out["ci"] = list(ev.bench.speedup_ci95)
        return out
    out["title"] = "It reads too far" if at == 3 else TITLES[ev.failure_type or "runtime"]
    if at == 2 and ev.gate:
        w, failed = ev.gate.worst_case, len(ev.gate.failed)
        if failed:
            out["facts"].append(["Hidden tests failed", f"{failed} of {len(ev.gate.cases)}"])
        for name in ev.gate.broken_relations:
            out["facts"].append(["Property broken", name.replace("_", " ")])
        if failed and w and w.worst_out is not None and w.worst_ref is not None:
            out["facts"] += [["It answered", _number(w.worst_out)], ["Correct answer", _number(w.worst_ref)]]
        elif failed and w and w.reason:
            out["facts"].append(["Worst test", w.reason])
    return out


def _in_words(ev: CandidateEval, at: int) -> str:
    """One plain sentence for the alert; the full message is in `error`."""
    if ev.failure_type == "safety":
        return "It asks for something maths code never needs. We never ran it."
    if at == 2:
        return "The code runs, but its answers are off."
    if at == 3:
        return "It uses memory that is not its own. The answers still look right, so most tests would miss it."
    if ev.failure_type == "sanity" and ev.bench and ev.bench.suspicious_reason:
        return "It gave right answers in the tests, but did not behave honestly when timed."
    if ev.failure_type == "slower":
        return "Its answers are right, but it does not clearly beat the original."
    if ev.failure_type == "timeout":
        return "It ran past the time limit, so we stopped it."
    lines = redact(scrub_paths(ev.error)).strip().splitlines()
    return (lines[0] if at == 0 else lines[-1]) if lines else ""


def repair_round(entry: Entry, spec: OperatorSpec, client: ChatClient, benchmark: Benchmark,
                 timeout_s: int) -> tuple[AgnesReply, str | None, CandidateEval, int]:
    """One real repair, exactly like a run's: the same prompt to the repair model, the same checks on
    fresh hidden inputs. Returns (reply, its code or None, verdict, seed)."""
    dtypes = list(spec.dtypes)
    reply = client.chat("repair", repair_messages(spec, dtypes, entry.code, entry.ev.failure_type or "runtime",
                                                  entry.ev.error))
    seed = new_seed()
    code, ev = _check_reply(reply, spec, dtypes, generate_cases(spec, seed, dtypes), seed, seed, timeout_s,
                            benchmark, {}, False)
    return reply, code, ev, seed


@dataclass(frozen=True)
class Entry:
    """A checked kernel, remembered so that a repair can only start from something the server checked itself."""
    operator: str
    code: str
    ev: CandidateEval
    round: int = 0


class Memory:
    """The last few checks, in memory only: gone when the server stops."""

    def __init__(self, size: int = 40) -> None:
        self._size, self._items, self._lock = size, OrderedDict(), threading.Lock()

    def add(self, entry: Entry) -> str:
        key = secrets.token_hex(8)
        with self._lock:
            self._items[key] = entry
            while len(self._items) > self._size:
                self._items.popitem(last=False)
        return key

    def get(self, key: str) -> Entry | None:
        with self._lock:
            return self._items.get(key)
