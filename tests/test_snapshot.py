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
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(DEMO.parent.parent / "results"))     # read only: the real recording
    files = build_snapshot([DEMO], tmp_path)
    assert {p.relative_to(tmp_path).as_posix() for p in files} == {"index.html", "runs/10/index.html",
                                                                   "board/index.html", "lab/index.html",
                                                                   "proof/index.html", "evidence/index.html"}
    assert (tmp_path / ".nojekyll").exists()

    index = (tmp_path / "index.html").read_text()
    proof = (tmp_path / "proof/index.html").read_text()
    evidence = (tmp_path / "evidence/index.html").read_text()
    page = (tmp_path / "runs/10/index.html").read_text()
    # Links carry a build version (cache-busting). Every page links to the runs and the board.
    assert re.search(r'href="proof/index\.html\?v=[0-9a-f]{10}', index)
    assert re.search(r'href="runs/10/index\.html\?v=[0-9a-f]{10}#runs', index)
    assert re.search(r'href="board/index\.html\?v=[0-9a-f]{10}', index)
    for html in (proof, evidence):
        assert re.search(r'href="\.\./runs/10/index\.html\?v=[0-9a-f]{10}#runs', html)
        assert re.search(r'href="\.\./board/index\.html\?v=[0-9a-f]{10}', html)
    assert re.search(r'href="\.\./\.\./index\.html\?v=[0-9a-f]{10}', page)
    assert 'class="cell"' in page and "Run #10" in page
    assert "read-only snapshot" in evidence and ">Start</a>" not in index       # nothing can be started here
    for html in (index, page, proof, evidence):                       # the visitor's own font, no download
        assert 'local("Times New Roman")' in html and "woff2" not in html
    for html in (index, page, proof, evidence):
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
    assert re.search(r'href="\.\./runs/10/index\.html\?v=[0-9a-f]{10}', board)
    assert 'href="/' not in board and 'src="/' not in board and "fetch(" not in board
    assert "Read-only snapshot" in board and "66,667 / year" in board and 'type="submit"' not in board
    assert SECRET not in board and "/Users/" not in board and "proven" not in board.lower()


    # "Break it" shows recorded checks: labelled as such, no server calls, nothing to type into, and the fix it
    # shows is called our own, not the AI's.
    broken = (tmp_path / "lab/index.html").read_text()
    for html in (index, page, board, proof, evidence):
        assert re.search(r'href="(\.\./)*lab/index\.html\?v=[0-9a-f]{10}', html)
    assert "real checks, recorded on" in broken and "our own good version" in broken and "<textarea" not in broken
    assert 'href="/' not in broken and "fetch(" not in broken and "AI wrote new code" not in broken
    assert SECRET not in broken and "/Users/" not in broken and "proven" not in broken.lower()


def test_public_front_page_button_opens_break_it_or_else_a_run(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(DEMO.parent.parent / "results"))     # read only: the real recording
    for folder, opens in (("with", "lab/index.html"), ("without", "runs/10/index.html")):
        if folder == "without":
            monkeypatch.setattr("agneskernel.snapshot.recorded_page", lambda: None)
        out = tmp_path / folder
        build_snapshot([DEMO], out)
        target = re.search(r'href="([^"?]+)[^"]*">Try Kernel<', (out / "index.html").read_text())[1]
        assert target == opens and (out / target).exists()


def test_the_film_is_copied_and_only_the_front_page_loads_it(tmp_path):
    files = build_snapshot([DEMO], tmp_path)
    source = Path(__file__).parent.parent / "agneskernel" / "static"
    for name in ("film.mp4", "film.webp"):
        assert (tmp_path / "assets" / name).read_bytes() == (source / name).read_bytes()
    for f in files:
        html = f.read_text()
        assert 'id="stage"' in html, f                                        # every page has the same background
        assert ('data-film="assets/film.mp4"' in html) == (f == tmp_path / "index.html"), f   # one page only


def test_snapshot_without_a_fitting_recording_has_no_break_it_page(tmp_path, monkeypatch):
    monkeypatch.setattr("agneskernel.snapshot.recorded_page", lambda: None)
    build_snapshot([DEMO], tmp_path)
    assert not (tmp_path / "lab").exists()
    for page in tmp_path.rglob("*.html"):
        assert "Break it" not in page.read_text()


def test_snapshot_keeps_unrelated_files(tmp_path):
    (tmp_path / "CNAME").write_text("example.org")
    build_snapshot([DEMO], tmp_path)
    assert (tmp_path / "CNAME").read_text() == "example.org"


def test_cli_snapshot(tmp_path):
    assert main(["snapshot", str(DEMO), "-o", str(tmp_path / "site")]) == 0
    assert (tmp_path / "site" / "runs" / "10" / "index.html").exists()
    assert json.loads(DEMO.read_text())["run"]["id"] == 10
