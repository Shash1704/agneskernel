"""Energy per call, from Intel/AMD RAPL counters where the OS lets us read them.

Linux exposes the CPU package's energy counter as
/sys/class/powercap/intel-rapl:0/energy_uj (microjoules, wraps at max_energy_range_uj).
The benchmark runner reads it before and after every timed call, so baseline and kernel
are measured the same way, interleaved. Recent kernels make the file root-only; then, and
on macOS and Windows, energy is "not measured on this machine" (None), never estimated.

It is whole-package energy: background activity is included in both sides equally.
"""

from __future__ import annotations

import os
from pathlib import Path

RAPL_DIR = Path("/sys/class/powercap/intel-rapl:0")
NOT_MEASURED = "not measured on this machine (needs a readable RAPL counter: Linux, x86)"


def rapl_path() -> str | None:
    """The energy counter file if this process can read it, else None."""
    f = RAPL_DIR / "energy_uj"
    try:
        if f.exists() and os.access(f, os.R_OK):
            int(f.read_text().strip())
            return str(f)
    except (OSError, ValueError):
        pass
    return None


def wrap_range_uj() -> int:
    try:
        return int((RAPL_DIR / "max_energy_range_uj").read_text().strip())
    except (OSError, ValueError):
        return 2**32


def saving_pct(baseline_j: float | None, candidate_j: float | None) -> float | None:
    """Percentage of energy saved per call by the kernel; None when not measured."""
    if not baseline_j or candidate_j is None:
        return None
    return 100.0 * (1.0 - candidate_j / baseline_j)
