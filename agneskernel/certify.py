"""Signed verification certificates for approved kernels.

When a person approves a kernel, we write, per dtype:

    kernels/approved/<operator>/<dtype>/kernel.py          the exact code that was approved
    kernels/approved/<operator>/<dtype>/result.json        accuracy and speed, for people to read
    kernels/approved/<operator>/<dtype>/certificate.json   the same evidence, signed

The certificate holds the SHA-256 of kernel.py, hashes of the operator spec and module,
the accuracy rule (ulp_k, ulp_floor, tolerances), per-case ULP errors, the metamorphic
relations, the seed, the speedup with its 95% CI and p-value, the roofline position,
the machine, the Agnes model IDs, who wrote the kernel (a model, or a person's edit),
who approved it, and when.

Signing: the payload is serialised as canonical JSON (sorted keys, no whitespace, no
NaN), then signed with Ed25519. The private key lives in .keys/private.pem (gitignored,
never leaves this laptop); keys/public.pem is committed, so anyone (CI, a teammate, a
judge) can check a certificate without being able to forge one.

A certificate says "verified within tolerance on the test suite", never "proven".
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agneskernel.config import PACKAGE_DIR

REPO = PACKAGE_DIR.parent
FORMAT = "agneskernel-certificate/1"
STATEMENT = ("Verified within tolerance on the test suite described here (hidden randomized and edge-case "
             "inputs, an oracle-based ULP rule, metamorphic relations) and benchmarked on the machine named. "
             "This is evidence from testing, not a proof of equivalence.")


def private_key_path() -> Path:
    return Path(os.environ.get("AGNES_SIGNING_KEY", REPO / ".keys" / "private.pem"))


def public_key_path() -> Path:
    return Path(os.environ.get("AGNES_PUBLIC_KEY", REPO / "keys" / "public.pem"))


def approved_dir() -> Path:
    return Path(os.environ.get("AGNES_APPROVED_DIR", REPO / "kernels" / "approved"))


def shown(path: Path) -> str:
    """A path as people should see it: relative to the repo when inside it (no home folder)."""
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


class CertifyError(Exception):
    """A certificate could not be written (no key, missing evidence, failed re-check)."""


# --- keys -------------------------------------------------------------------------------

def keygen(force: bool = False) -> tuple[Path, Path]:
    """Create an Ed25519 key pair. Refuses to overwrite: a new key invalidates every
    certificate signed with the old one."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    priv_path, pub_path = private_key_path(), public_key_path()
    if (priv_path.exists() or pub_path.exists()) and not force:
        raise CertifyError(f"A key already exists ({priv_path if priv_path.exists() else pub_path}). "
                           "A new key invalidates every existing certificate; pass --force to replace it.")
    key = Ed25519PrivateKey.generate()
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.parent.mkdir(parents=True, exist_ok=True)
    priv_bytes = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                   serialization.NoEncryption())
    fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # owner-only from the start
    with os.fdopen(fd, "wb") as f:
        f.write(priv_bytes)
    pub_path.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                       serialization.PublicFormat.SubjectPublicKeyInfo))
    return priv_path, pub_path


def _load_private():
    from cryptography.hazmat.primitives import serialization

    path = private_key_path()
    if not path.exists():
        raise CertifyError(f"No signing key at {path}. Run `python -m agneskernel.cli keygen` first.")
    return serialization.load_pem_private_key(path.read_bytes(), password=None)


def _load_public(path: Path | None = None):
    from cryptography.hazmat.primitives import serialization

    path = path or public_key_path()
    if not path.exists():
        raise CertifyError(f"No public key at {path}.")
    return serialization.load_pem_public_key(path.read_bytes())


def key_id(public_key) -> str:
    """Short fingerprint of a public key: the first 16 hex digits of SHA-256 of its raw bytes."""
    from cryptography.hazmat.primitives import serialization

    raw = public_key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return hashlib.sha256(raw).hexdigest()[:16]


# --- canonical JSON and signing ---------------------------------------------------------

def canonical(obj: Any) -> bytes:
    """The exact bytes that are signed: sorted keys, no whitespace, UTF-8, no NaN/Infinity."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sign(payload: dict) -> dict:
    key = _load_private()
    return {"certificate": payload,
            "signature": {"algorithm": "Ed25519", "key_id": key_id(key.public_key()),
                          "value": base64.b64encode(key.sign(canonical(payload))).decode()}}


def check_signature(signed: dict, public_key=None) -> str | None:
    """None if the signature is valid for this public key, else what is wrong."""
    from cryptography.exceptions import InvalidSignature

    try:
        pub = public_key or _load_public()
    except CertifyError as e:
        return str(e)
    sig = signed.get("signature") or {}
    if sig.get("algorithm") != "Ed25519" or "value" not in sig or "certificate" not in signed:
        return "not a signed certificate (missing signature)"
    if sig.get("key_id") != key_id(pub):
        return f"signed with a different key ({sig.get('key_id')}), not keys/public.pem ({key_id(pub)})"
    try:
        pub.verify(base64.b64decode(sig["value"]), canonical(signed["certificate"]))
    except (InvalidSignature, ValueError):
        return "signature does not match the certificate's contents (edited after signing?)"
    return None


@dataclass
class CertCheck:
    path: Path
    operator: str | None
    dtype: str | None
    problems: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems


def verify_dir(folder: Path, public_key=None) -> CertCheck:
    """Check one kernels/approved/<op>/<dtype>/ folder: signed, untampered, in the right place."""
    op, dtype = folder.parent.name, folder.name
    cert_path, kernel_path = folder / "certificate.json", folder / "kernel.py"
    if not kernel_path.exists():
        return CertCheck(folder, op, dtype, ["kernel.py is missing"])
    if not cert_path.exists():
        return CertCheck(folder, op, dtype, ["unsigned: certificate.json is missing"])
    try:
        signed = json.loads(cert_path.read_text())
    except json.JSONDecodeError as e:
        return CertCheck(folder, op, dtype, [f"certificate.json is not valid JSON: {e}"])
    problems = []
    bad_sig = check_signature(signed, public_key)
    if bad_sig:
        problems.append(bad_sig)
    payload = signed.get("certificate") or {}
    if payload.get("format") != FORMAT:
        problems.append(f"unknown certificate format {payload.get('format')!r}")
    actual = sha256_file(kernel_path)
    if payload.get("kernel_sha256") != actual:
        problems.append(f"hash mismatch: kernel.py is {actual[:12]}..., "
                        f"the certificate says {str(payload.get('kernel_sha256'))[:12]}...")
    if (payload.get("operator"), payload.get("dtype")) != (op, dtype):
        problems.append(f"certificate is for {payload.get('operator')}/{payload.get('dtype')}, "
                        f"but sits in {op}/{dtype}")
    return CertCheck(folder, op, dtype, problems)


def approved_folders(root: Path | None = None) -> list[Path]:
    """Every kernels/approved/<op>/<dtype>/ folder (with a kernel.py or a certificate)."""
    root = root or approved_dir()
    if not root.exists():
        return []
    return sorted(p for p in root.glob("*/*") if p.is_dir() and any(p.glob("*.*")))


# --- building a certificate from an approved run ------------------------------------------

def _spec_hashes(operator: str) -> tuple[str, str]:
    import inspect

    from agneskernel.registry import get_operator

    op = get_operator(operator)
    return sha256_text(canonical(op.spec.model_dump(mode="json")).decode()), sha256_text(inspect.getsource(op.module))


def _clean(x: Any) -> Any:
    """Make a value canonical-JSON safe: non-finite floats become strings."""
    if isinstance(x, float) and (x != x or x in (float("inf"), float("-inf"))):
        return repr(x)
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def evidence_complete(gate: dict | None, bench: dict | None) -> bool:
    """True when a run's stored results include the M12 ULP checks and the M13 CI."""
    return bool(gate and bench and bench.get("ok") and bench.get("speedup_ci95")
                and any(c.get("check") for c in gate.get("cases", [])))


def models_used(attempts: list[dict], writer: str, repair: str) -> tuple[str, str]:
    """The writer and repair models that really answered in this run. The settings (`writer`, `repair`) only
    fill in for a run with no such attempt: a kernel from the local backup must not be credited to Agnes."""
    from agneskernel.local_client import is_local
    from agneskernel.pipeline import HUMAN_EDIT

    real = [a for a in attempts if a.get("model") and a["model"] != HUMAN_EDIT]
    first = next((a["model"] for a in real if a["round"] == 0), writer)
    return first, next((a["model"] for a in real if a["round"] > 0), first if is_local(first) else repair)


def build_payload(*, operator: str, dtype: str, code: str, gate: dict, bench: dict, run: dict,
                  author: str, approver: str, note: str | None, seed: int, check: str) -> dict:
    """The certificate contents for one dtype (pure: unit-tested)."""
    from agneskernel.config import get_settings
    from agneskernel.registry import get_operator

    spec = get_operator(operator).spec
    tol = spec.tolerance_for(dtype)
    spec_sha, module_sha = _spec_hashes(operator)
    cases = {c["name"]: {k: c.get(k) for k in ("passed", "check", "oracle", "oracle_note", "max_ulp_cand",
                                               "max_ulp_base", "ulp_ratio", "max_abs", "rel_l2", "allclose_ok")}
             for c in gate["cases"] if c["name"].startswith(dtype + "/")}
    bcase = next((c for c in bench.get("cases", []) if c["dtype"] == dtype), None)
    if bcase is None:
        raise CertifyError(f"no benchmark for {dtype} in this run")
    single = next((c["speedup"] for c in ((bench.get("single_thread") or {}).get("cases") or [])
                   if c["dtype"] == dtype), None)
    settings = get_settings()
    writer, repairer = models_used(run.get("attempts") or [], settings.writer_model, settings.repair_model)
    return _clean({
        "format": FORMAT,
        "statement": STATEMENT,
        "operator": operator,
        "dtype": dtype,
        "kernel_file": "kernel.py",
        "kernel_sha256": sha256_text(code),
        "spec_sha256": spec_sha,
        "operator_module_sha256": module_sha,
        "accuracy": {
            "rule": "worst ULP error <= ulp_k x max(reference's worst ULP error, ulp_floor), against a "
                    "higher-precision oracle; tolerance check where no oracle exists",
            "ulp_k": spec.ulp_k, "ulp_floor": spec.ulp_floor,
            "tolerance": {"rtol": tol.rtol, "atol": tol.atol},
            "cases": cases,
            "all_passed": all(c["passed"] for c in cases.values()) and bool(cases),
        },
        "metamorphic": gate.get("metamorphic") or {},
        "seeds": {"policy": "a fresh random seed per run; the hidden inputs are generated from it and never "
                            "shown to the model", "seed": seed, "evidence_from": check},
        "performance": {
            "baseline": spec.baseline, "shape": bcase["shape"],
            "speedup": bcase["speedup"], "speedup_ci95": bcase.get("speedup_ci95"),
            "mann_whitney_p": bcase.get("mann_whitney_p"), "significant": bench.get("significant"),
            "baseline_median_ns": bcase["baseline"]["median_ns"], "kernel_median_ns": bcase["candidate"]["median_ns"],
            "threads": bench.get("threads"), "pinned": bench.get("pinned"), "repeats": bench.get("repeats"),
            "single_thread_speedup": single,
            "roofline": {"kernel": bcase.get("candidate_roof"), "baseline": bcase.get("baseline_roof")},
            "energy_saving_pct": bench.get("energy_saving_pct"),
        },
        "machine": {"name": bench.get("machine") or "", "info": run.get("machine_info") or {}},
        "provenance": {"run_id": run["id"], "writer_model": writer,
                       "repair_model": repairer, "kernel_author": author,
                       "rounds": len({a["round"] for a in run.get("attempts") or []}),
                       "candidates": len(run.get("attempts") or [])},
        "approval": {"approver": approver, "note": note or "",
                     "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
    })


def write_approved(payload: dict, code: str, root: Path | None = None) -> Path:
    """Write kernel.py, result.json and the signed certificate.json for one dtype."""
    folder = (root or approved_dir()) / payload["operator"] / payload["dtype"]
    tmp = folder.with_name(folder.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "kernel.py").write_text(code)
    if sha256_file(tmp / "kernel.py") != payload["kernel_sha256"]:
        raise CertifyError("kernel.py on disk does not hash to the certified value")
    result = {k: payload[k] for k in ("operator", "dtype", "accuracy", "metamorphic", "performance", "machine")}
    (tmp / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    (tmp / "certificate.json").write_text(json.dumps(sign(payload), indent=2, sort_keys=True) + "\n")
    if folder.exists():  # a newer approval for the same operator and dtype replaces the old one
        shutil.rmtree(folder)
    tmp.rename(folder)
    return folder


def certify_run(store, run_id: int, approver: str | None = None, note: str | None = None,
                reverify: bool = False) -> list[Path]:
    """Certify an approved run: one folder per dtype. Uses the run's own stored evidence when it
    is complete (M12 ULP checks and M13 CI); otherwise, or with reverify, re-checks the kernel now
    on fresh hidden inputs and a fresh benchmark, and refuses if it no longer passes."""
    from agneskernel.bench import run_benchmark
    from agneskernel.config import get_settings
    from agneskernel.inputs import generate_cases, new_seed
    from agneskernel.pipeline import HUMAN_EDIT, apply_benchmark, evaluate_code, recheck
    from agneskernel.server import run_detail

    _load_private()  # fail early, before any work, if there is no key
    run = run_detail(store, run_id)
    if run["status"] != "approved":
        raise CertifyError(f"run {run_id} is '{run['status']}': only approved runs are certified")
    final = run.get("final_attempt") or {}
    code = final.get("code")
    if not code:
        raise CertifyError(f"run {run_id} has no final kernel")
    reviews = [r for r in run["reviews"] if r["decision"] == "approve"]
    approver = approver or (reviews[-1]["reviewer"] if reviews else None) or "unnamed reviewer"
    note = note if note is not None else (reviews[-1]["note"] if reviews else None)
    if final.get("model") == HUMAN_EDIT:
        author = f"human edit by {final.get('author') or approver}"
    else:
        author = final.get("model") or "unknown"
    gate, bench, seed, check = final.get("gate"), final.get("bench"), run["seed"], "the approved run"
    if reverify or not evidence_complete(gate, bench):
        from agneskernel.registry import get_operator

        spec = get_operator(run["operator"]).spec
        seed = new_seed()
        ev = evaluate_code(code, spec, generate_cases(spec, seed, run["dtypes"]), seed=seed)
        if ev.passed:
            ev = apply_benchmark(ev, run_benchmark(code, spec, run["dtypes"], seed))
        rechecks = get_settings().rechecks
        if ev.passed and rechecks:
            ev = recheck(code, spec, run["dtypes"], rechecks, seed + 10_000).failure or ev
        if not ev.passed:
            raise CertifyError(f"run {run_id} no longer passes the current checks "
                               f"({ev.failure_type}): {(ev.error or '').splitlines()[0][:300]}")
        gate, bench, check = ev.gate.model_dump(), ev.bench.model_dump(), "a re-check at certification time"
    folders = []
    for dtype in run["dtypes"]:
        payload = build_payload(operator=run["operator"], dtype=dtype, code=code, gate=gate, bench=bench,
                                run=run, author=author, approver=approver, note=note, seed=seed, check=check)
        folders.append(write_approved(payload, code))
    return folders
