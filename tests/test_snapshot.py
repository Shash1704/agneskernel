"""Tests for the static, read-only snapshot used for GitHub Pages."""

import json
import re
from pathlib import Path

from agneskernel.cli import main
from agneskernel.snapshot import build_snapshot
from agneskernel.store import Store, load_export

DEMO = Path(__file__).parent.parent / "demo" / "run_10.json"
SECRET = "sk-test-must-never-reach-the-snapshot"


def test_import_run_keeps_original_ids():
    data = load_export(DEMO)
    store = Store(":memory:")
    assert store.import_run(data) == 10
    assert [a["id"] for a in store.attempts(10)] == [a["id"] for a in data["attempts"]]
    assert store.get_run(10)["status"] == data["run"]["status"]


def test_snapshot_is_static_relative_and_read_only(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_API_KEY", SECRET)
    files = build_snapshot([DEMO], tmp_path)
    assert {p.relative_to(tmp_path).as_posix() for p in files} == {"index.html", "runs/10/index.html",
                                                                   "board/index.html"}
    assert (tmp_path / ".nojekyll").exists()

    index = (tmp_path / "index.html").read_text()
    page = (tmp_path / "runs/10/index.html").read_text()
    # Front page = the results; "See the runs" opens the featured run. Links carry a build version (cache-busting).
    assert re.search(r'href="runs/10/index\.html\?v=[0-9a-f]{10}', index)
    assert re.search(r'href="\.\./\.\./index\.html\?v=[0-9a-f]{10}', page)
    assert 'class="cell"' in page and "Run #10" in page
    assert "read-only snapshot" in index and "See the runs" in index
    assert 'src: url("assets/archivo-latin.woff2")' in index and 'url("../../assets/archivo-latin.woff2")' in page
    assert (tmp_path / "assets/archivo-latin.woff2").stat().st_size > 10_000
    assert (tmp_path / "assets/archivo-OFL.txt").exists()             # the licence travels with the font
    for html in (index, page):
        assert 'href="/' not in html and 'src="/' not in html   # works under github.io/<repo>/
        assert "fetch(" not in html and "data-decision" not in html and 'id="start-btn"' not in html
        assert SECRET not in html and "/Users/" not in html
        assert "proven" not in html.lower()
    assert "Read-only snapshot" in page
    # The editor is shown, but checking an edit needs the server: the page says so, never fakes a result.
    assert 'id="edit-code"' in page and 'id="edit-copy"' in page
    assert "Not checked: this snapshot has no server" in page
    # The run page still shows the real content.
    assert "Verified within tolerance" in page and "1.69×" in page and 'class="diff"' in page

    # M11: the board is in the snapshot too, with relative links and a read-only calculator.
    board = (tmp_path / "board/index.html").read_text()
    assert re.search(r'href="board/index\.html\?v=[0-9a-f]{10}', index)
    assert re.search(r'href="\.\./runs/10/index\.html\?v=[0-9a-f]{10}', board)
    assert 'href="/' not in board and 'src="/' not in board and "fetch(" not in board
    assert "Read-only snapshot" in board and "66,667 / year" in board and 'type="submit"' not in board
    assert SECRET not in board and "/Users/" not in board and "proven" not in board.lower()


def test_snapshot_keeps_unrelated_files(tmp_path):
    (tmp_path / "CNAME").write_text("example.org")
    build_snapshot([DEMO], tmp_path)
    assert (tmp_path / "CNAME").read_text() == "example.org"


def test_cli_snapshot(tmp_path):
    assert main(["snapshot", str(DEMO), "-o", str(tmp_path / "site")]) == 0
    assert (tmp_path / "site" / "runs" / "10" / "index.html").exists()
    assert json.loads(DEMO.read_text())["run"]["id"] == 10
