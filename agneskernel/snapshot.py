"""Static, read-only copy of the web UI, built from exported runs (for GitHub Pages).

GitHub Pages can only serve files, so it cannot run the pipeline, call Agnes or take a
review. Instead we render the same templates and view code the live server uses, from
export files (which already have local paths scrubbed), and write plain HTML:

    out/index.html             the runs page
    out/runs/<id>/index.html   one page per run

No API key is read or written, and the pages contain no controls that change anything.
"""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path

from agneskernel.server import TEMPLATES, index_context, run_page_context
from agneskernel.store import Store, load_export

REPO_URL = "https://github.com/Shash1704/agneskernel"


def _machine_label(run: dict) -> str:
    import json

    info = json.loads(run.get("machine_info_json") or "{}")
    parts = [info.get("platform"), f"{info['cpu_count']} cores" if info.get("cpu_count") else None]
    return " · ".join(p for p in parts if p) or "the team's machine"


def build_snapshot(exports: list[Path], out_dir: Path, repo_url: str = REPO_URL) -> list[Path]:
    """Render the runs page and one page per exported run into out_dir. Returns the files written."""
    out_dir = Path(out_dir)
    # Only replace what we generate; anything else in the folder is left alone.
    shutil.rmtree(out_dir / "runs", ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("")  # serve files as-is (no Jinja-like processing by Pages)

    written: list[Path] = []
    with closing(Store(":memory:")) as store:
        run_ids = [store.import_run(load_export(e)) for e in exports]
        common = {"static": True, "repo_url": repo_url,
                  "snapshot_machine": _machine_label(store.get_run(run_ids[0]))}

        # Links are relative so the site works under github.io/<repo>/ and from disk.
        ctx = index_context(store, run_url="runs/{}/index.html")
        ctx.update(common, home="index.html", run_url="runs/{}/index.html")
        written.append(_write(out_dir / "index.html", TEMPLATES.get_template("index.html").render(ctx)))

        for run_id in run_ids:
            ctx = run_page_context(store, run_id, run_url="../{}/index.html")
            ctx.update(common, home="../../index.html", run_url="../{}/index.html")
            page = out_dir / "runs" / str(run_id) / "index.html"
            written.append(_write(page, TEMPLATES.get_template("run.html").render(ctx)))
    return written


def _write(path: Path, html: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    return path
