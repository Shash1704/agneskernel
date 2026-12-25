"""Run candidate code in a separate, restricted Python process.

Why a subprocess: a buggy or hostile kernel can crash, hang, or eat memory. Running it in
`python -I` (isolated: ignores PYTHON* env vars and user site-packages, does not put the
script folder on sys.path) with a minimal environment (no API key), a wall-clock timeout,
and on Linux CPU/memory rlimits, keeps the parent process (and our key) safe. On macOS the child also
runs under the system's own sandbox (`confine`): no network, no other programs, no reading of your files
and no writing outside its temporary folder, even for code that got past the safety scan.

Inputs and outputs travel as .npy files in a fresh temp directory. Reference outputs are
computed in the parent and never enter the sandbox.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from agneskernel.failures import FailureType
from agneskernel.inputs import Case

STDERR_LIMIT = 2000

RUNNER = r'''
"""Sandbox runner: load candidate.py, call kernel(*args) on every case, save outputs."""
import importlib.util, json, sys, traceback
from pathlib import Path

work = Path(sys.argv[1])

def finish(result):
    (work / "result.json").write_text(json.dumps(result))
    sys.exit(0)

try:
    import numpy as np
    spec = importlib.util.spec_from_file_location("candidate", work / "candidate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    kernel = mod.kernel
except Exception:
    finish({"ok": False, "failure_type": "compile", "case": None, "error": traceback.format_exc()})

try:
    from numba.core.errors import NumbaError
except Exception:
    NumbaError = ()

def load_args(prefix, kinds):
    # Arrays come back as arrays; scalars (e.g. n_rows) come back as plain Python numbers.
    vals = [np.load(work / f"{prefix}_{j}.npy") for j in range(len(kinds))]
    return tuple(v.item() if k == "scalar" else v for v, k in zip(vals, kinds))

manifest = json.loads((work / "manifest.json").read_text())
for i, entry in enumerate(manifest):
    name = entry["name"]
    args = load_args(f"in_{i:04d}", entry["kinds"])
    # Byte copies of every input, to prove afterwards that the kernel left them alone: a kernel
    # that writes its answer into its input can still return the right array.
    before = [a.tobytes() if isinstance(a, np.ndarray) else None for a in args]
    try:
        out = kernel(*args)
    except NumbaError:  # typing/lowering errors surface on first call with new types
        finish({"ok": False, "failure_type": "compile", "case": name, "error": traceback.format_exc()})
    except Exception:
        finish({"ok": False, "failure_type": "runtime", "case": name, "error": traceback.format_exc()})
    if not isinstance(out, np.ndarray):
        finish({"ok": False, "failure_type": "runtime", "case": name,
                "error": f"kernel returned {type(out).__name__}, expected numpy.ndarray"})
    shared = [j for j, a in enumerate(args) if isinstance(a, np.ndarray) and np.shares_memory(out, a)]
    if shared:
        finish({"ok": False, "failure_type": "runtime", "case": name,
                "error": f"kernel returned its input argument(s) {shared} (or a view of them); "
                         "return a new array"})
    changed = [j for j, (a, b) in enumerate(zip(args, before)) if b is not None and a.tobytes() != b]
    if changed:
        finish({"ok": False, "failure_type": "runtime", "case": name,
                "error": f"kernel modified its input argument(s) {changed} in place; inputs must be left unchanged "
                         "(write the result into a new array)"})
    np.save(work / f"out_{i:04d}.npy", out)
finish({"ok": True})
'''


class SandboxResult(BaseModel):
    ok: bool
    failure_type: FailureType | None = None
    case: str | None = None          # the input case that triggered the failure, if any
    error: str = ""                  # truncated traceback / stderr
    workdir: str

    def output(self, index: int) -> np.ndarray:
        return np.load(Path(self.workdir) / f"out_{index:04d}.npy")


# A crash leaves no Python traceback, so this is all the repair model will learn about it.
# Numba does no bounds checking by default, so a bad index reads/writes wild memory
# (SIGSEGV/SIGBUS) instead of raising IndexError like NumPy would.
CRASH_HINTS = {
    "SIGSEGV": "segmentation fault: almost always an out-of-bounds array index (Numba does not "
               "bounds-check). Check loop ranges, row/column order, and the shape of `out`.",
    "SIGBUS": "bus error: almost always an out-of-bounds or misaligned memory access (Numba does "
              "not bounds-check). Check loop ranges, row/column order, and the shape of `out`.",
    "SIGABRT": "aborted: Numba/LLVM hit an internal error, often from unsupported types or "
               "constructs. Simplify the code and use plain loops over NumPy arrays.",
    "SIGKILL": "killed: most likely exceeded the memory limit. Avoid large temporary arrays.",
    "SIGXCPU": "exceeded the CPU-time limit. Remove redundant passes and any infinite loops.",
    "SIGFPE": "floating-point/arithmetic exception, e.g. integer division by zero.",
}


def describe_exit(returncode: int) -> str:
    """Turn a raw exit code into a sentence a person (or the repair model) can act on.
    On POSIX, subprocess reports death-by-signal N as returncode -N."""
    if returncode >= 0:
        return f"The kernel process exited with code {returncode} without reporting a result."
    try:
        name = signal.Signals(-returncode).name
    except ValueError:
        return f"The kernel process was killed by unknown signal {-returncode}."
    hint = CRASH_HINTS.get(name, "the process was terminated by the operating system.")
    return f"The kernel process crashed with {name} (exit code {returncode}): {hint}"


def _truncate(text: str, limit: int = STDERR_LIMIT) -> str:
    # Keep the END of a traceback: that is where the actual error message is.
    return text if len(text) <= limit else "...[truncated]...\n" + text[-limit:]


def _limits(mem_bytes: int, cpu_s: int):
    """preexec_fn for Linux: cap address space and CPU seconds of the child."""
    def apply() -> None:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    return apply


SANDBOX_EXEC = "/usr/bin/sandbox-exec"     # ships with macOS


def sandbox_profile(workdir: Path) -> str:
    """The macOS sandbox rules for one kernel process. Later rules win. Reading system files stays
    allowed (Python and NumPy load from many places); reading personal and temporary files does not."""
    def sub(path: str | Path) -> str:
        text = str(path).replace("\\", "\\\\").replace('"', '\\"')
        return f'(subpath "{text}")'

    # Both the virtual environment and the Python it was made from.
    python = " ".join(sub(p) for p in dict.fromkeys(
        (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())))
    work = sub(workdir.resolve())
    private = " ".join(map(sub, ("/Users", "/Volumes", "/private/tmp", "/private/var/folders")))
    return f"""(version 1)
(allow default)
(deny network*)
(deny appleevent-send)
(deny mach-lookup)
(deny signal (target others))
(deny process-exec*)
(allow process-exec* {python})
(deny file-write*)
(allow file-write* {work} (literal "/dev/null"))
(deny file-read-data {private})
(allow file-read-data {work} {python})
"""


@lru_cache(maxsize=1)
def _mac_sandbox_works() -> bool:
    """Try it once: it is refused when this process is itself inside another sandbox."""
    if sys.platform != "darwin" or not Path(SANDBOX_EXEC).exists():
        return False
    try:
        return subprocess.run([SANDBOX_EXEC, "-p", "(version 1)(allow default)", "/usr/bin/true"],
                              capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def confine(cmd: list[str], workdir: Path) -> list[str]:
    """The same command inside the operating system's sandbox, where this machine has one."""
    return [SANDBOX_EXEC, "-p", sandbox_profile(workdir), *cmd] if _mac_sandbox_works() else cmd


def isolation() -> str:
    """One honest line about how kernels are confined on this machine."""
    if _mac_sandbox_works():
        return "macOS sandbox: no network, no other programs, no access to your files; no memory or CPU-time limit"
    limits = "memory and CPU-time limits" if sys.platform.startswith("linux") else "a time limit only"
    return f"separate process with {limits}; no file or network protection from the operating system"


def minimal_env(workdir: Path, threads: int | None = None) -> dict[str, str]:
    """Only what Python/Numba need. Deliberately excludes AGNES_API_KEY and everything else."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(workdir),
        "NUMBA_CACHE_DIR": str(workdir / ".numba_cache"),
    }
    if threads:
        env["OMP_NUM_THREADS"] = env["NUMBA_NUM_THREADS"] = str(threads)
    return env


def save_args(workdir: Path, prefix: str, args: tuple) -> list[str]:
    """Write each argument as <prefix>_<j>.npy and return its kind ("array" or "scalar").
    .npy keeps memory order, so a non-contiguous (Fortran-order) case survives the trip."""
    kinds = []
    for j, a in enumerate(args):
        kinds.append("array" if isinstance(a, np.ndarray) else "scalar")
        np.save(workdir / f"{prefix}_{j}.npy", np.asarray(a))
    return kinds


def run_in_sandbox(
    code: str,
    cases: list[Case],
    workdir: Path,
    timeout_s: int = 60,
    threads: int | None = None,
    mem_bytes: int = 4 * 1024**3,
    cpu_s: int = 120,
) -> SandboxResult:
    """Run `kernel` from `code` on every case inside `workdir` (caller owns its cleanup)."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "candidate.py").write_text(code)
    (workdir / "runner.py").write_text(RUNNER)
    manifest = [{"name": c.name, "kinds": save_args(workdir, f"in_{i:04d}", c.args)}
                for i, c in enumerate(cases)]
    (workdir / "manifest.json").write_text(json.dumps(manifest))

    preexec = _limits(mem_bytes, cpu_s) if sys.platform.startswith("linux") else None
    try:
        proc = subprocess.run(
            confine([sys.executable, "-I", str(workdir / "runner.py"), str(workdir)], workdir),
            cwd=workdir, env=minimal_env(workdir, threads), timeout=timeout_s,
            capture_output=True, text=True, preexec_fn=preexec,
        )
    except subprocess.TimeoutExpired as e:
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return SandboxResult(ok=False, failure_type="timeout", workdir=str(workdir),
                             error=_truncate(f"Timed out after {timeout_s}s (includes Numba compile).\n{stderr}"))

    result_file = workdir / "result.json"
    if not result_file.exists():
        # Process died without reporting: segfault, rlimit kill, out-of-memory...
        # Put the explanation last: _truncate keeps the END of the text.
        stderr = proc.stderr.strip()
        detail = f"{stderr}\n{describe_exit(proc.returncode)}" if stderr else describe_exit(proc.returncode)
        return SandboxResult(ok=False, failure_type="runtime", workdir=str(workdir), error=_truncate(detail))
    r = json.loads(result_file.read_text())
    if r["ok"]:
        return SandboxResult(ok=True, workdir=str(workdir))
    return SandboxResult(ok=False, failure_type=r["failure_type"], case=r.get("case"),
                         error=_truncate(r["error"]), workdir=str(workdir))
