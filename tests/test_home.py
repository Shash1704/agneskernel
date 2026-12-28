"""The front page shows only what the evidence on disk supports."""

import ast
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agneskernel import home, server
from agneskernel.registry import get_operator
from agneskernel.store import Store, load_export

REPO = Path(__file__).parent.parent
DEMO = REPO / "demo"


@pytest.fixture(autouse=True)
def approved(tmp_path, monkeypatch) -> Path:
    """A copy of the real signed kernels, checked with the real public key (conftest hides both)."""
    root = tmp_path / "approved"
    shutil.copytree(REPO / "kernels" / "approved", root)
    monkeypatch.setenv("AGNES_APPROVED_DIR", str(root))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(REPO / "keys" / "public.pem"))
    return root


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "t.db"))
    return TestClient(server.app)


def test_numbers_come_from_the_signed_certificates(approved):
    kernels = home.approved_kernels()
    assert len(kernels) >= 6
    for k in kernels:
        for dtype, d in k["dtypes"].items():
            cert = json.loads((approved / k["operator"] / dtype / "certificate.json").read_text())["certificate"]
            assert d["speedup"] == cert["performance"]["speedup"] and d["sha"] == cert["kernel_sha256"]


def test_a_tampered_kernel_is_not_shown(approved):
    before = {k["operator"]: set(k["dtypes"]) for k in home.approved_kernels()}
    f = approved / "stencil5" / "float64" / "kernel.py"
    f.write_text(f.read_text().replace("0.25", "0.26"))
    after = {k["operator"]: set(k["dtypes"]) for k in home.approved_kernels()}
    assert "float64" in before["stencil5"] and "float64" not in after["stencil5"]
    assert {**after, "stencil5": before["stencil5"]} == before


def test_tamper_changes_exactly_one_character():
    assert home.tamper("out = 0.25 * s") == ("0.25", "0.26")
    assert home.tamper("x = 1.0") is None and home.tamper("n = 3") is None


def test_journey_explains_every_kernel_of_run_24():
    store = Store(":memory:")
    store.import_run(load_export(DEMO / "run_24.json"))
    j = home.kernel_journey(store, home.approved_kernels())
    flat = {k["label"]: k for r in j["rounds"] for k in r["kernels"]}
    assert j["run_id"] == 24 and j["count"] == len(flat) == 9
    assert sum(k["mark"] == "kept" for k in flat.values()) == 1
    assert {label: k["stage"] for label, k in flat.items()} == {   # index into home.STAGES
        "0A": 2, "0B": 1, "0C": 2, "1A": 4, "1B": 3, "1C": 4, "2A": 3, "2B": 5, "2C": 3}
    assert "47 of 54" in flat["0A"]["text"] and "0.71×" in flat["1B"]["text"] and "3.44×" in flat["2B"]["text"]
    assert "12 more fresh sets" in flat["2B"]["text"]
    # Rule 5: no speedup is quoted for a kernel that failed a check of accuracy.
    assert all("faster" not in k["text"] for k in flat.values() if k["mark"] == "bad" and k["stage"] in (0, 1, 2, 4))


def test_home_page_without_any_runs_still_shows_the_kernels(client):
    html = client.get("/evidence").text
    assert 'id="race"' in html and 'id="cert"' in html and 'id="red"' in html
    assert 'id="journey"' not in html                       # no recorded run in this database
    front = client.get("/").text
    assert 'href="/dashboard#start"' in front and "9.347" in front and 'result = gelu(x)' in front
    assert "proven" not in html.lower() + front.lower()
    for page in (html, front):                              # works offline: the computer's own font, no download
        assert "https://fonts" not in page and 'local("Times New Roman")' in page
        assert not re.search(r"src:[^;]*url\(", page)


def test_home_says_that_small_arrays_do_not_gain_only_where_that_was_measured(client, tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(tmp_path / "results"))
    assert "#sizes" not in client.get("/evidence").text and "On small arrays" not in client.get("/").text
    shutil.copytree(REPO / "results", tmp_path / "results")
    assert "On small ones the original is faster" in client.get("/evidence").text
    assert "On small arrays the original can be faster" in client.get("/").text
    assert 'id="sizes"' in client.get("/board").text


def test_home_page_with_nothing_approved(client, tmp_path, monkeypatch):
    monkeypatch.setattr(home, "approved_dir", lambda: tmp_path / "none")
    r = client.get("/")
    assert r.status_code == 200 and "Ready to use" not in r.text and "What could you save" not in r.text
    assert client.get("/evidence").status_code == client.get("/proof").status_code == 200


def test_the_film_comes_from_this_server_and_only_on_the_front_page(client):
    r = client.get("/static/film.mp4", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and r.headers["content-type"] == "video/mp4"   # browsers ask for a film in pieces
    assert 'data-film="/static/film.mp4"' in client.get("/").text
    for url in ("/dashboard", "/board", "/lab", "/redteam", "/fleet", "/proof", "/evidence"):
        page = client.get(url).text
        assert 'id="stage"' in page and "film.mp4" not in page, url


def test_dashboard_is_the_working_page(client):
    assert "Kernel runs" in client.get("/dashboard").text


def test_every_page_links_to_every_other_page(client):
    for path in ("/lab", "/proof", "/evidence", "/board", "/redteam", "/fleet", "/dashboard"):
        menu = client.get(path).text.split('aria-label="Main"')[1].split("</nav>")[0]
        links = re.findall(r'href="([^"]+)"[^>]*>([^<]+)<', menu)
        links = [x for x in links if "AgnesKernel" not in x[1]]        # the logo
        assert links == [("/", "Home"), ("/dashboard#runs", "Runs"), ("/board", "Board"), ("/lab", "Break it"),
                         ("/redteam", "Red team"), ("/fleet", "Fleet"), ("/proof", "Proof")], path


def test_front_page_has_one_button_to_the_working_part_instead_of_a_menu(client):
    html = client.get("/").text
    assert 'aria-label="Main"' not in html and "New run" not in html
    assert re.search(r'href="/dashboard#start">Try Kernel<', html)
    footer = html.split('<footer class="bottom"')[1]
    for url in ("/dashboard#runs", "/board", "/lab", "/redteam", "/fleet", "/proof"):      # still one click away
        assert f'href="{url}"' in footer, url


def test_home_savings_use_the_same_formula_as_savings_py(client):
    from agneskernel.savings import yearly_savings
    from agneskernel.store import Store as S
    typical = home.home_context(S(":memory:"))["typical"]
    assert f"it runs {typical:.2f}× faster" in client.get("/").text
    assert yearly_savings(200_000, 0.2, typical).money_saved == pytest.approx(200_000 * 0.2 * (1 - 1 / typical))


def test_proof_counts_come_from_saved_results(client, tmp_path, monkeypatch, approved):
    planted = len(list((REPO / "agneskernel" / "redteam" / "bugs").glob("*.py")))      # the page may not go stale
    assert f"{planted}<small> of {planted}</small>" in client.get("/proof").text
    signed = len(list((REPO / "kernels" / "approved").glob("*/*/certificate.json")))
    assert signed >= 14 and f"{signed}<small> of {signed}</small>" in client.get("/proof").text
    assert "Intel" not in client.get("/proof").text             # no results from another computer in this folder
    shutil.copytree(REPO / "results", tmp_path / "results")
    monkeypatch.setenv("AGNES_RESULTS_DIR", str(tmp_path / "results"))
    intel = home.other_computers(home.approved_kernels())[0]
    assert (intel["verified"], intel["not_faster"], intel["failed"], intel["total"]) == (10, 1, 1, 12)
    html = client.get("/proof").text
    assert "10<small> of 12</small>" in html and "Also faster on an Intel computer" in html
    f = approved / "stencil5" / "float64" / "kernel.py"         # a changed kernel is neither signed nor counted
    f.write_text(f.read_text().replace("0.25", "0.26"))
    html = client.get("/proof").text
    assert f"{signed - 1}<small> of {signed}</small>" in html and "9<small> of 11</small>" in html


def test_the_code_to_paste_really_runs_for_every_approved_kernel(client):
    """Each "Use it" snippet, run as shown, gives the operator's answer."""
    names = {k["operator"] for k in home.approved_kernels()}
    assert len(names) >= 7
    for name in names:
        op = get_operator(name)
        case = op.module.make_cases(np.dtype("float64"), tuple(op.spec.shapes[1]), np.random.default_rng(0))[0]
        code = home.snippet(name)
        call = ast.parse(code).body[-1].value
        space = dict(zip([a.id for a in call.args], case.args, strict=True))
        exec(code, space)
        np.testing.assert_allclose(space["result"], op.module.reference(*case.args), rtol=1e-9, atol=1e-9)
    page = client.get("/").text
    assert "result = filter3x3(image, weights)" in page and 'id="copy"' in page
