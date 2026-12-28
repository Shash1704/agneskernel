"""Static, read-only copy of the web UI, built from exported runs (for GitHub Pages).

GitHub Pages can only serve files, so it cannot run the pipeline, call Agnes or take a
review. Instead we render the same templates and view code the live server uses, from
export files (which already have local paths scrubbed), and write plain HTML:

    out/index.html             the front page (home.py), like the server's "/"
    out/proof/index.html       three facts, linking to out/evidence/index.html (all of the evidence)
    out/runs/<id>/index.html   one dashboard per run
    out/board/index.html       the results board of the exported runs (calculator read-only)
    out/lab/index.html         "Break it" with recorded checks (only if results/lab.json is up to date)
    out/assets/                the bundled font and its licence

GitHub Pages lets browsers keep a page for 10 minutes, so every internal link carries
?v=<build hash>: a rebuilt site always gets new URLs and is fetched fresh.

No API key is read or written, and the pages contain no controls that change anything.
"""

from __future__ import annotations

import hashlib
import shutil
from contextlib import closing
from pathlib import Path

from agneskernel.certify import approved_dir
from agneskernel.home import home_context
from agneskernel.lab import GOOD_DIR, recorded_page
from agneskernel.results import results_dir
from agneskernel.server import (
    TEMPLATES,
    board_context,
    run_page_context,
)
from agneskernel.store import Store, load_export

REPO_URL = "https://github.com/Shash1704/agneskernel"


def _machine_label(run: dict) -> str:
    import json

    info = json.loads(run.get("machine_info_json") or "{}")
    parts = [info.get("platform"), f"{info['cpu_count']} cores" if info.get("cpu_count") else None]
    return " · ".join(p for p in parts if p) or "the team's machine"


def build_version(exports: list[Path]) -> str:
    """Short hash of everything that shapes the pages: exports, templates and view code."""
    pkg = Path(__file__).parent
    h = hashlib.sha1()
    for f in [*map(Path, exports), *sorted((pkg / "templates").rglob("*.html")),
              *sorted((pkg / "static").glob("*.css")),
              *sorted(results_dir().glob("*.json")),
              *sorted(f for f in approved_dir().glob("*/*/*") if f.is_file()),
              *sorted(GOOD_DIR.glob("*.py")), pkg / "lab.py",
              pkg / "redteam" / "latest.json", pkg / "home.py",
              pkg / "ui.py", pkg / "server.py", pkg / "snapshot.py", pkg / "results.py"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def build_snapshot(exports: list[Path], out_dir: Path, repo_url: str = REPO_URL) -> list[Path]:
    """Render the front page, the board and one page per exported run into out_dir. Returns the files written."""
    out_dir = Path(out_dir)
    # Only replace what we generate; anything else in the folder is left alone.
    for name in ("runs", "board", "lab", "proof", "evidence", "assets"):
        shutil.rmtree(out_dir / name, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("")  # serve files as-is (no Jinja-like processing by Pages)

    written: list[Path] = []
    with closing(Store(":memory:")) as store:
        run_ids = [store.import_run(load_export(e)) for e in exports]
        common = {"static": True, "repo_url": repo_url,
                  "snapshot_machine": _machine_label(store.get_run(run_ids[0]))}

        # Links are relative so the site works under github.io/<repo>/ and from disk.
        v = f"?v={build_version(exports)}"
        # What "Runs" opens: the run the front page tells, else the newest. (The server's
        # /dashboard prefers a run waiting for review, but nobody can review anything here.)
        front = home_context(store)
        featured = front["journey"]["run_id"] if front["journey"] else max(run_ids)
        lab = recorded_page()
        links = lambda up: {"home": f"{up}index.html{v}", "runs_url": f"{up}runs/{featured}/index.html{v}",
                            "run_url": f"{up}runs/{{}}/index.html{v}", "board_url": f"{up}board/index.html{v}",
                            "proof_url": f"{up}proof/index.html{v}", "evidence_url": f"{up}evidence/index.html{v}",
                            "lab_url": f"{up}lab/index.html{v}" if lab else None,
                            "font_url": f"{up}assets/archivo-latin.woff2"}
        for name in ("archivo-latin.woff2", "archivo-OFL.txt"):
            (out_dir / "assets").mkdir(exist_ok=True)
            shutil.copy(Path(__file__).parent / "static" / name, out_dir / "assets" / name)

        ctx = {**front, **common, **links("")}
        written.append(_write(out_dir / "index.html", TEMPLATES.get_template("home.html").render(ctx)))
        for name in ("proof", "evidence"):
            ctx = {**front, **common, **links("../")}
            html = TEMPLATES.get_template(f"{name}.html").render(ctx)
            written.append(_write(out_dir / name / "index.html", html))

        for run_id in run_ids:
            ctx = run_page_context(store, run_id, run_url=links("../../")["run_url"])
            ctx.update(common, **links("../../"))
            page = out_dir / "runs" / str(run_id) / "index.html"
            written.append(_write(page, TEMPLATES.get_template("run.html").render(ctx)))

        ctx = board_context(store)
        ctx.update(common, **links("../"))
        written.append(_write(out_dir / "board" / "index.html", TEMPLATES.get_template("board.html").render(ctx)))
        if lab:
            ctx = {**lab, **common, **links("../")}
            written.append(_write(out_dir / "lab" / "index.html", TEMPLATES.get_template("lab.html").render(ctx)))
    return written


def _write(path: Path, html: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return path
