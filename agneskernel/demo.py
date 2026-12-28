"""Demo helpers: the committed demo database, and a throwaway copy of everything to demo on.

`cli demo-db` builds demo/demo.db from exported runs. `cli demo` starts the web app on copies in
.demo/, made fresh each time, so approving, rejecting or editing in front of judges can never
change the real run log or replace a signed kernel in kernels/approved/.
"""

from __future__ import annotations

import os
import shutil
from contextlib import closing
from pathlib import Path

from agneskernel.redact import redact
from agneskernel.store import Store, load_export

REPO = Path(__file__).parent.parent
DEMO_DB = REPO / "demo" / "demo.db"
SCRATCH = REPO / ".demo"


def build_demo_db(exports: list[Path], out: Path = DEMO_DB) -> list[int]:
    """One SQLite file holding the exported runs with their original ids. Refuses to write key-like text."""
    datas = [load_export(e) for e in exports]
    for path, data in zip(exports, datas, strict=True):
        texts = [v for part in ([data["run"]], data["attempts"], data["reviews"]) for row in part
                 for v in row.values() if isinstance(v, str)]
        if any(redact(t) != t for t in texts):
            raise ValueError(f"{path} contains text that looks like an API key; not writing it to {out.name}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with closing(Store(tmp)) as store:
        ids = [store.import_run(d) for d in sorted(datas, key=lambda d: d["run"]["id"])]
        store.conn.execute("VACUUM")
    tmp.replace(out)     # only a complete file ever takes the old one's place
    return ids


def prepare(scratch: Path = SCRATCH) -> dict[str, str]:
    """Fresh copies of the demo database and the approved kernels, and the settings that select them."""
    from agneskernel.certify import approved_dir

    if not DEMO_DB.exists():
        raise FileNotFoundError("demo/demo.db is missing: build it with `cli demo-db demo/run_*.json`.")
    source = approved_dir()
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    shutil.copy(DEMO_DB, scratch / "demo.db")
    if source.exists():
        shutil.copytree(source, scratch / "approved")
    _add_other_computers(scratch)
    return {"AGNES_DB_PATH": str(scratch / "demo.db"), "AGNES_APPROVED_DIR": str(scratch / "approved")}


def _add_other_computers(scratch: Path) -> None:
    """Put the saved results of other computers (results/fleet-*.json) into the demo copy, through the same
    check as an upload on /fleet: results for a kernel that is not the approved one are ignored."""
    from agneskernel.fleet.coordinator import FleetStore, approved_bundles
    from agneskernel.fleet.protocol import OfflineResults
    from agneskernel.results import results_dir

    bundles, _ = approved_bundles(scratch / "approved")
    with closing(FleetStore(scratch / "demo.db")) as fleet:
        for f in sorted(results_dir().glob("fleet-*.json")):
            fleet.add_offline(OfflineResults.model_validate_json(f.read_text(encoding="utf-8")), set(bundles))


def serve(port: int = 8000) -> None:
    """Run the web app on the copies. Blocks until Ctrl+C."""
    import uvicorn

    os.environ.update(prepare())
    uvicorn.run("agneskernel.server:app", host="127.0.0.1", port=port, log_level="warning")
