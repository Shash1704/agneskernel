"""M14: signed certificates, the approved-kernel folder, and the CI kernel gate.

Every test uses its own key pair and approved folder in tmp_path; the real .keys/ and
kernels/approved/ are never touched."""

import json
import os

import pytest

from agneskernel import certify, server, verify
from agneskernel.bench import BenchCase, BenchResult, Timing
from agneskernel.cli import main
from agneskernel.server import EditIn, ReviewIn
from tests.test_pipeline_offline import reply
from tests.test_sandbox import GOOD_NUMBA
from tests.test_server import page, start_and_finish, use_fake


@pytest.fixture(autouse=True)
def keys(tmp_path, monkeypatch):
    monkeypatch.setenv("AGNES_SIGNING_KEY", str(tmp_path / "keys" / "private.pem"))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(tmp_path / "pub" / "public.pem"))
    monkeypatch.setenv("AGNES_APPROVED_DIR", str(tmp_path / "approved"))
    monkeypatch.setenv("AGNES_DB_PATH", str(tmp_path / "server.db"))
    monkeypatch.setenv("AGNES_API_KEY", "sk-test-not-real")
    real_load = server.load_spec
    monkeypatch.setattr(server, "load_spec",
                        lambda name: real_load(name).model_copy(update={"shapes": [[1, 7], [16, 33]]}))
    return tmp_path


def bench_with_ci(s: float = 3.0):
    """A benchmark stand-in with full M13 evidence (CI, p-value)."""
    def bench(code, spec, dtypes, seed):
        t, c = Timing(median_ns=1e6, p10_ns=1e6, p90_ns=1e6), Timing(median_ns=1e6 / s, p10_ns=1e6 / s, p90_ns=1e6 / s)
        cases = [BenchCase(dtype=d, shape=[16, 33], baseline=t, candidate=c, speedup=s,
                           speedup_ci95=(s - 0.1, s + 0.1), mann_whitney_p=1.5e-11, n=30) for d in dtypes]
        return BenchResult(ok=True, cases=cases, speedup=s, speedup_ci95=(s - 0.1, s + 0.1), mann_whitney_p=1.5e-11,
                           significant=True, threads=1, machine="test machine")
    return bench


def approved_run(monkeypatch, reviewer="Shashwat") -> tuple[int, dict]:
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: bench_with_ci())
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    return run_id, server.review_run(run_id, ReviewIn(decision="approve", note="looks right", reviewer=reviewer))


# --- keys and signatures ------------------------------------------------------------------

def test_keygen_writes_a_private_owner_only_key_and_refuses_to_overwrite(keys):
    priv, pub = certify.keygen()
    assert priv.exists() and pub.exists()
    assert oct(os.stat(priv).st_mode & 0o777) == "0o600"
    assert b"PRIVATE" not in pub.read_bytes()
    with pytest.raises(certify.CertifyError, match="already exists"):
        certify.keygen()


def test_canonical_json_is_deterministic_and_refuses_nan():
    assert certify.canonical({"b": 1, "a": [1.5, "x"]}) == b'{"a":[1.5,"x"],"b":1}'
    assert certify.canonical({"a": 1, "b": 2}) == certify.canonical({"b": 2, "a": 1})
    with pytest.raises(ValueError):
        certify.canonical({"x": float("nan")})


def test_signature_detects_an_edited_certificate_and_a_different_key(keys, tmp_path, monkeypatch):
    certify.keygen()
    signed = certify.sign({"operator": "softmax", "speedup": 2.0})
    assert certify.check_signature(signed) is None
    forged = json.loads(json.dumps(signed))
    forged["certificate"]["speedup"] = 20.0  # inflate the claim after signing
    assert "does not match" in certify.check_signature(forged)
    monkeypatch.setenv("AGNES_SIGNING_KEY", str(tmp_path / "other" / "private.pem"))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(tmp_path / "other" / "public.pem"))
    certify.keygen()  # an attacker's own key pair
    assert "different key" in certify.check_signature(signed)


# --- approval writes a signed folder ------------------------------------------------------

def test_approval_writes_a_signed_certificate_with_the_evidence(keys, monkeypatch):
    certify.keygen()
    run_id, out = approved_run(monkeypatch)
    assert out["status"] == "approved" and out["certificates"]
    folder = keys / "approved" / "softmax" / "float32"
    assert {p.name for p in folder.iterdir()} == {"kernel.py", "result.json", "certificate.json"}
    assert certify.verify_dir(folder).ok
    cert = json.loads((folder / "certificate.json").read_text())["certificate"]
    assert cert["kernel_sha256"] == certify.sha256_file(folder / "kernel.py")
    assert (folder / "kernel.py").read_text() == GOOD_NUMBA
    assert cert["approval"]["approver"] == "Shashwat" and cert["approval"]["note"] == "looks right"
    assert cert["provenance"]["run_id"] == run_id and cert["provenance"]["kernel_author"]
    assert cert["performance"]["speedup_ci95"] == [2.9, 3.1] and cert["performance"]["mann_whitney_p"] == 1.5e-11
    assert cert["accuracy"]["all_passed"] and cert["accuracy"]["ulp_k"] == 2
    assert all(c["check"] for c in cert["accuracy"]["cases"].values())
    assert cert["metamorphic"] and all(cert["metamorphic"].values())
    assert cert["seeds"]["seed"] and "not a proof" in cert["statement"]
    assert not __import__("re").search(r"\bproven\b", json.dumps(cert).lower())
    # The run page shows the certificate as signed.
    html = server.run_page(page(f"/runs/{run_id}/page"), run_id).body.decode()
    assert "signed" in html and "approved/softmax/float32" in html and "certificate invalid" not in html


def test_approval_without_a_key_still_approves_but_says_it_is_not_signed(monkeypatch):
    _, out = approved_run(monkeypatch)
    assert out["status"] == "approved" and "keygen" in out["not_certified"]


def second_run(monkeypatch, speedup: float) -> int:
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: bench_with_ci(speedup))
    use_fake(monkeypatch, [reply(GOOD_NUMBA + "\n# another version\n")])
    return start_and_finish()


def refusal(run_id: int, **kw) -> server.HTTPException:
    with pytest.raises(server.HTTPException) as e:
        server.review_run(run_id, ReviewIn(decision="approve", **kw))
    assert server.get_run(run_id)["status"] == "awaiting_review"      # refused means nothing changed
    return e.value


def test_approving_needs_a_name_but_rejecting_does_not(keys, monkeypatch):
    certify.keygen()
    run_id = second_run(monkeypatch, 3.0)
    for name in (None, "", "   "):
        e = refusal(run_id, reviewer=name)
        assert e.status_code == 422 and "your name" in e.detail
    assert not (keys / "approved").exists()
    assert server.review_run(run_id, ReviewIn(decision="reject"))["status"] == "rejected_by_reviewer"


def test_replacing_an_approved_kernel_needs_confirmation(keys, monkeypatch):
    certify.keygen()
    old, _ = approved_run(monkeypatch)
    folder = keys / "approved" / "softmax" / "float32"
    before = {f.name: f.read_bytes() for f in folder.iterdir()}
    new = second_run(monkeypatch, 2.0)

    e = refusal(new, reviewer="Yash")
    r = e.detail["replacement"]
    assert e.status_code == 409 and r["operator"] == "softmax" and r["slower"] and not r["older"]
    assert [(x["dtype"], x["old_run"], x["old_speedup"], x["new_speedup"], x["approver"]) for x in r["rows"]] == [
        ("float32", old, 3.0, 2.0, "Shashwat")]
    refusal(new, reviewer="Yash", replaces="0" * 64)                     # a made-up confirmation
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == before

    out = server.review_run(new, ReviewIn(decision="approve", reviewer="Yash", replaces=r["token"]))
    assert out["status"] == "approved" and len(out["certificates"]) == 1
    assert json.loads((folder / "certificate.json").read_text())["certificate"]["provenance"]["run_id"] == new


def test_a_confirmation_does_not_cover_a_kernel_approved_since(keys, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    waiting, faster = second_run(monkeypatch, 2.0), second_run(monkeypatch, 5.0)
    stale = refusal(waiting, reviewer="Yash").detail["replacement"]["token"]
    token = refusal(faster, reviewer="Yash").detail["replacement"]["token"]
    server.review_run(faster, ReviewIn(decision="approve", reviewer="Yash", replaces=token))
    r = refusal(waiting, reviewer="Yash", replaces=stale).detail["replacement"]
    assert r["older"] and r["slower"] and r["rows"][0]["old_run"] == faster


def test_a_damaged_certificate_still_asks(keys, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    (keys / "approved" / "softmax" / "float32" / "certificate.json").write_text("{broken")
    rows = refusal(second_run(monkeypatch, 2.0), reviewer="Yash").detail["replacement"]["rows"]
    assert rows[0]["dtype"] == "float32" and rows[0]["old_run"] is None


def test_a_human_edit_is_certified_with_the_editors_name(keys, monkeypatch):
    certify.keygen()
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: bench_with_ci())
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    edited = GOOD_NUMBA + "\n# reviewed by hand\n"
    assert server.edit_kernel(run_id, EditIn(code=edited, editor="Saachi"))["accepted"]
    server.review_run(run_id, ReviewIn(decision="approve", reviewer="Shashwat"))
    folder = keys / "approved" / "softmax" / "float32"
    cert = json.loads((folder / "certificate.json").read_text())["certificate"]
    assert cert["provenance"]["kernel_author"] == "human edit by Saachi"
    assert cert["approval"]["approver"] == "Shashwat"
    assert (folder / "kernel.py").read_text() == edited


def test_certify_refuses_runs_that_are_not_approved(keys, monkeypatch):
    certify.keygen()
    monkeypatch.setattr(server, "default_benchmark", lambda threads=None: bench_with_ci())
    use_fake(monkeypatch, [reply(GOOD_NUMBA)])
    run_id = start_and_finish()
    with server.closing(server.open_store()) as store, pytest.raises(certify.CertifyError, match="only approved"):
        certify.certify_run(store, run_id)


# --- tampering: the CI kernel gate ----------------------------------------------------------

def test_one_character_change_is_a_hash_mismatch_and_is_never_executed(keys, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    folder = keys / "approved" / "softmax" / "float32"
    k = folder / "kernel.py"
    k.write_text(k.read_text().replace("float64", "float32", 1))  # the demo PR's one-character-ish change
    check = certify.verify_dir(folder)
    assert not check.ok and any("hash mismatch" in p for p in check.problems)

    def must_not_run(*a, **kw):
        raise AssertionError("tampered code was executed")
    monkeypatch.setattr(verify, "evaluate_code", must_not_run)
    v = verify.check_approved(folder, bench=False)
    assert not v.ok and v.stage == "certificate"
    assert main(["verify-cert"]) == 1 and main(["verify", "--no-bench"]) == 1


def test_unsigned_moved_and_resigned_by_another_key_all_fail(keys, tmp_path, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    folder = keys / "approved" / "softmax" / "float32"
    # moved: a float32 certificate placed in the float64 slot
    moved = keys / "approved" / "softmax" / "float64"
    moved.mkdir()
    for f in folder.iterdir():
        (moved / f.name).write_bytes(f.read_bytes())
    assert any("sits in softmax/float64" in p for p in certify.verify_dir(moved).problems)
    # unsigned
    (moved / "certificate.json").unlink()
    assert certify.verify_dir(moved).problems == ["unsigned: certificate.json is missing"]
    # re-signed with someone else's key: CI only trusts keys/public.pem
    real_pub = (keys / "pub" / "public.pem").read_bytes()
    monkeypatch.setenv("AGNES_SIGNING_KEY", str(tmp_path / "evil" / "private.pem"))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(tmp_path / "evil" / "public.pem"))
    certify.keygen()
    payload = json.loads((folder / "certificate.json").read_text())["certificate"]
    (folder / "certificate.json").write_text(json.dumps(certify.sign(payload)))
    monkeypatch.setenv("AGNES_PUBLIC_KEY", str(keys / "pub" / "public.pem"))
    assert (keys / "pub" / "public.pem").read_bytes() == real_pub
    assert any("different key" in p for p in certify.verify_dir(folder).problems)


def test_verify_reruns_the_gate_on_fresh_inputs_and_passes_a_good_kernel(keys, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    v = verify.check_approved(keys / "approved" / "softmax" / "float32", bench=False, seed=12345)
    assert v.ok, v.problems
    assert main(["verify-cert"]) == 0


def test_cli_certify_asks_before_it_replaces_another_runs_kernel(keys, monkeypatch, capsys):
    """The web page has asked this since the approval of run 17 was lost; the command did not."""
    certify.keygen()
    first, _ = approved_run(monkeypatch)
    cert = keys / "approved" / "softmax" / "float32" / "certificate.json"
    newer = json.loads(cert.read_text())
    newer["certificate"]["provenance"]["run_id"] = 99      # pretend another run is the approved one
    cert.write_text(json.dumps(certify.sign(newer["certificate"])))
    before = cert.read_bytes()
    assert main(["certify", str(first)]) == 1
    out = capsys.readouterr().out
    assert "already has an approved kernel" in out and "run 99" in out and "--replace" in out
    assert cert.read_bytes() == before
    assert main(["certify", str(first), "--replace"]) == 0
    assert json.loads(cert.read_text())["certificate"]["provenance"]["run_id"] == first
    assert main(["certify", str(first)]) == 0              # signing the same run again needs no question


def test_verify_fails_a_signed_kernel_that_no_longer_passes_the_gate(keys, monkeypatch):
    """A signature proves who approved what, not that it is still correct: a stricter spec
    or a new edge case can fail a signed kernel, and CI must say so."""
    certify.keygen()
    approved_run(monkeypatch)
    folder = keys / "approved" / "softmax" / "float32"

    class Failed:
        passed, failure_type, error = False, "numerical", "worst ULP 40 > 2 x 1"
    monkeypatch.setattr(verify, "evaluate_code", lambda *a, **kw: Failed())
    v = verify.check_approved(folder, bench=False)
    assert not v.ok and v.stage == "gate" and "ULP" in v.problems[0]


def test_verify_flags_a_speed_drop_on_the_same_machine(keys, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    folder = keys / "approved" / "softmax" / "float32"
    monkeypatch.setattr(verify, "machine_name", lambda: "test machine")
    monkeypatch.setattr(verify, "run_benchmark", lambda code, spec, dtypes, seed, **kw: bench_with_ci(2.0)(
        code, spec, dtypes, seed))
    v = verify.check_approved(folder, bench=True)
    assert not v.ok and v.stage == "benchmark" and "speed dropped" in v.problems[0] and "twice" in v.problems[0]


def test_verify_measures_a_slow_result_once_more_before_calling_it_a_drop(keys, monkeypatch):
    certify.keygen()
    approved_run(monkeypatch)
    folder, speeds = keys / "approved" / "softmax" / "float32", [2.0, 2.9, 99.0]
    monkeypatch.setattr(verify, "machine_name", lambda: "test machine")
    monkeypatch.setattr(verify, "run_benchmark", lambda code, spec, dtypes, seed, **kw: bench_with_ci(speeds.pop(0))(
        code, spec, dtypes, seed))
    v = verify.check_approved(folder, bench=True)
    assert v.ok and v.speed == "2.90x on a second measurement (2.00x on the first), certified 3.00x"
    assert speeds == [99.0]        # measured twice, not until it looks good
    monkeypatch.setattr(verify, "run_benchmark", lambda code, spec, dtypes, seed, **kw: bench_with_ci(2.8)(
        code, spec, dtypes, seed))
    assert verify.check_approved(folder, bench=True).ok  # within 15%
    monkeypatch.setattr(verify, "machine_name", lambda: "another laptop")
    monkeypatch.setattr(verify, "run_benchmark", lambda code, spec, dtypes, seed, **kw: bench_with_ci(1.5)(
        code, spec, dtypes, seed))
    v = verify.check_approved(folder, bench=True)
    assert v.ok and "another machine" in v.speed


def test_no_approved_kernels_is_not_an_error():
    assert main(["verify", "--no-bench"]) == 0 and main(["verify-cert"]) == 0


def test_verify_external_reports_a_bad_header_and_keeps_going(tmp_path):
    (tmp_path / "team").mkdir()
    (tmp_path / "team" / "broken.py").write_text("def kernel(x):\n    return x\n")
    out = verify.verify_external(bench=False, root=tmp_path)
    assert len(out) == 1 and not out[0].ok and out[0].stage == "header"


def test_the_real_signing_key_is_gitignored():
    ignored = (certify.REPO / ".gitignore").read_text()
    assert ".keys/" in ignored
