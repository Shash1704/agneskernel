"""Central settings: reads environment variables (and a local .env file) once.

Everything that might change between machines or demos — model IDs, base URL, prices,
limits — lives here so no other module hardcodes it. Tolerances live in the per-operator
YAML specs, not here, because they differ by operator.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
SPECS_DIR = PACKAGE_DIR / "specs"

# The signed kernels, public key and measurements: next to the package in the repo, inside it when pip-installed.
DATA_DIR = PACKAGE_DIR / "_data" if (PACKAGE_DIR / "_data").is_dir() else PACKAGE_DIR.parent

# override=False: a real environment variable always wins over the .env file. The path is spelled out because
# the default search walks up the folders, and an installed library must not read its user's own .env.
load_dotenv(PACKAGE_DIR.parent / ".env", override=False)


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    base_url: str
    writer_model: str
    repair_model: str
    # USD per 1M tokens
    writer_price_in: float
    writer_price_out: float
    repair_price_in: float
    repair_price_out: float
    max_repair_rounds: int
    sandbox_timeout_s: int
    db_path: str
    # Reasoning models (agnes-2.5-flash) think before answering, and the thinking counts
    # toward this limit. Agnes's default (~4096) can be used up before any code is written.
    max_output_tokens: int
    # Threads for BOTH baseline and candidate during benchmarking (0 = all cores).
    bench_threads: int
    # API retry policy (free tier ~30 req/min): bounded exponential backoff with jitter.
    max_retries: int = 5
    backoff_cap_s: float = 30.0
    # R11: a full run must finish within this many seconds (0 = no limit).
    run_budget_s: float = 300.0
    # Requests per minute to Agnes, process-wide (0 = no throttle). Free tier is ~30.
    max_rpm: float = 30.0
    # M16: kernels asked for per round (best-of-N), and whether repair prompts show past repairs.
    candidates: int = 3
    memory: bool = True
    # Fresh hidden input sets the kernel to be kept must also pass (0 = off). 12 catch
    # a kernel that fails 1 set in 6 about 89% of the time, one that fails 1 in 28 about 35%.
    rechecks: int = 12
    # The emergency backup writer on this laptop (local_client.py), used only when asked for.
    local_url: str = "http://127.0.0.1:11434"
    local_model: str = "qwen2.5-coder:7b"


def get_settings() -> Settings:
    """Build Settings from the current environment. The API key may be None (offline/tests)."""
    return Settings(
        api_key=os.environ.get("AGNES_API_KEY") or None,
        base_url=os.environ.get("AGNES_BASE_URL", "https://apihub.agnes-ai.com/v1"),
        writer_model=os.environ.get("AGNES_WRITER_MODEL", "agnes-3.0-flash"),
        repair_model=os.environ.get("AGNES_REPAIR_MODEL", "agnes-2.5-flash"),
        writer_price_in=_float("AGNES_WRITER_PRICE_IN", 0.05),
        writer_price_out=_float("AGNES_WRITER_PRICE_OUT", 0.15),
        repair_price_in=_float("AGNES_REPAIR_PRICE_IN", 0.0),
        repair_price_out=_float("AGNES_REPAIR_PRICE_OUT", 0.0),
        max_repair_rounds=_int("AGNES_MAX_REPAIR_ROUNDS", 3),
        sandbox_timeout_s=_int("AGNES_SANDBOX_TIMEOUT_S", 60),
        bench_threads=_int("AGNES_BENCH_THREADS", 0) or (os.cpu_count() or 1),
        max_output_tokens=_int("AGNES_MAX_OUTPUT_TOKENS", 16384),
        db_path=os.environ.get("AGNES_DB_PATH", str(PACKAGE_DIR.parent / "agneskernel.db")),
        run_budget_s=_float("AGNES_RUN_BUDGET_S", 300.0),
        max_rpm=_float("AGNES_MAX_RPM", 30.0),
        candidates=min(max(_int("AGNES_CANDIDATES", 3), 1), 8),
        memory=os.environ.get("AGNES_MEMORY", "1") not in ("0", "false", "no"),
        rechecks=min(max(_int("AGNES_RECHECKS", 12), 0), 50),
        local_url=os.environ.get("AGNES_LOCAL_URL", Settings.local_url),
        local_model=os.environ.get("AGNES_LOCAL_MODEL", Settings.local_model),
    )
