"""The front page, /proof and /evidence: what AgnesKernel achieved, told from evidence that is already on disk.

Nothing here is typed in by hand. Every number comes from one of these places:
  * kernels/approved/*/*/certificate.json   speeds, errors, authors (only if the certificate checks out)
  * the run log (or an exported run)        what happened to each kernel of one approved run
  * agneskernel/redteam/latest.json         the saved red-team results
  * results/fleet-*.json                    the approved kernels checked on another computer
A part whose data is missing is left out of the page.
"""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path

from agneskernel import sizes
from agneskernel.certify import approved_dir, approved_folders, verify_dir
from agneskernel.results import results_dir
from agneskernel.spec import load_spec
from agneskernel.store import Store
from agneskernel.ui import FAIL_STAGE, kind_of, round_label

NAMES = {"gelu": "GELU", "stencil5": "Stencil", "spmm_csr": "Sparse matrix multiply", "layernorm": "LayerNorm",
         "softmax": "Softmax", "rmsnorm": "RMSNorm", "pairdist": "Pairwise distance",
         "filter3x3": "Image filter"}
USES = {"gelu": "Used in AI language models", "stencil5": "Used to simulate heat and weather",
        "spmm_csr": "Used in search and recommendations", "layernorm": "Used to keep AI models stable",
        "softmax": "Used to turn scores into percentages", "rmsnorm": "A lighter version of LayerNorm",
        "pairdist": "Used to find similar items", "filter3x3": "Used to blur, sharpen and find edges"}
ARGS = {"filter3x3": "image, weights"}      # clearer than the short names in the signature
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
PACKAGE_URL = "https://github.com/Shash1704/agneskernel/archive/main.zip"
STAGES = ["Safety", "Compile", "Accuracy", "Speed", "Re-check", "Approval"]
ROUND_TITLES = {"write": "First try", "repair": "Repair", "speed": "Make it faster", "edit": "Human edit"}
STAGE_OF = {"extract": 0, "safety": 0, "sandbox": 1, "gate": 2, "bench": 3}
FRESH_SET_FAILURE = "Passed the first set of hidden inputs but failed a fresh one"   # written by pipeline.recheck


def display_name(operator: str) -> str:
    return NAMES.get(operator, operator)


def in_words(n: int) -> str:
    return WORDS[n] if n < len(WORDS) else str(n)


def approved_kernels(root: Path | None = None) -> list[dict]:
    """One entry per operator, fastest first. A folder that is unsigned or was changed after
    signing is skipped: its numbers no longer describe the code next to them."""
    ops: dict[str, dict] = {}
    for folder in approved_folders(root or approved_dir()):
        check = verify_dir(folder)
        if not check.ok:
            continue
        cert = json.loads((folder / "certificate.json").read_text())["certificate"]
        perf, who = cert["performance"], cert["provenance"]
        op = ops.setdefault(check.operator, {"operator": check.operator, "name": display_name(check.operator),
                                             "baseline": perf["baseline"], "dtypes": {}})
        op["dtypes"][check.dtype] = {
            "folder": folder, "speedup": perf["speedup"], "ci": perf["speedup_ci95"],
            "single": perf.get("single_thread_speedup"),
            "baseline_ms": perf["baseline_median_ns"] / 1e6, "kernel_ms": perf["kernel_median_ns"] / 1e6,
            "repeats": perf["repeats"], "run_id": who["run_id"], "author": who["kernel_author"],
            "approver": cert["approval"]["approver"], "sha": cert["kernel_sha256"],
            "cases": cert["accuracy"]["cases"], "cores": cert["machine"]["info"].get("cpu_count"),
            "machine": cert["machine"]["name"], "date": cert["approval"]["approved_at"][:10],
        }
    return sorted(ops.values(), key=lambda o: -max(d["speedup"] for d in o["dtypes"].values()))


def snippet(operator: str) -> str:
    """The lines someone pastes into their own program; the call takes the operator's own arguments."""
    names = ARGS.get(operator) or ", ".join(
        a.arg for a in ast.parse(load_spec(operator).signature + ": ...").body[0].args.args)
    return (f"# Install once, in the terminal:\n# pip install {PACKAGE_URL}\n"
            f'from agneskernel.library import load\n{operator} = load("{operator}")\nresult = {operator}({names})')


def race_data(kernels: list[dict]) -> list[dict]:
    """What the page's script needs to draw the race (plain JSON)."""
    keys = ("speedup", "single", "baseline_ms", "kernel_ms")
    return [{"operator": k["operator"], "name": k["name"], "use": USES.get(k["operator"], ""),
             "baseline": k["baseline"], "snippet": snippet(k["operator"]),
             "dtypes": {d: {key: v[key] for key in keys} for d, v in k["dtypes"].items()}} for k in kernels]


def tamper(source: str) -> tuple[str, str] | None:
    """(old, new) text of a one-digit change to the first decimal number in the code, e.g. 0.25 -> 0.26."""
    m = re.search(r"\b\d+\.\d*[1-8]\b", source)
    return (m[0], m[0][:-1] + str(int(m[0][-1]) + 1)) if m else None


def certificate_demo(kernels: list[dict]) -> dict | None:
    """The approved kernel shown next to its certificate. The stencil is preferred: it is short
    and has a coefficient (0.25) anyone can see is wrong once it is changed."""
    choices = [(k, d) for k in kernels for d in k["dtypes"]]
    choices.sort(key=lambda kd: (kd[0]["operator"] != "stencil5", kd[1] != "float64"))
    for k, dtype in choices:
        info = k["dtypes"][dtype]
        source = (info["folder"] / "kernel.py").read_bytes().decode()   # exact bytes: they are what was signed
        change = tamper(source)
        if change is None or "\r" in source:      # a browser text box would rewrite \r and break the hash
            continue
        ulps = [(c["max_ulp_cand"], c["max_ulp_base"]) for c in info["cases"].values()
                if c.get("max_ulp_cand") is not None and c.get("max_ulp_base") is not None]
        return {**info, "name": k["name"], "dtype": dtype, "baseline": k["baseline"], "source": source,
                "change": change, "path": f"kernels/approved/{k['operator']}/{dtype}/kernel.py",
                "passed": sum(c["passed"] for c in info["cases"].values()), "total": len(info["cases"]),
                "ulp": tuple(max(side) for side in zip(*ulps, strict=True)) if ulps else None}
    return None


def _failed_reason(gate: dict) -> str:
    """The gate's own reason for the worst failed case (or the first failed one)."""
    failed = [c for c in gate["cases"] if not c["passed"]]
    worst = max(failed, key=lambda c: c.get("used") or 0) if failed else {}
    return worst.get("reason") or ""


def _outcome(a: dict, final: bool, status: str, approver: str | None, rechecks: str | None) -> dict:
    """Where one kernel stopped (index into STAGES), a short title and one sentence with the numbers."""
    gate, bench = json.loads(a["gate_json"] or "null"), json.loads(a["bench_json"] or "null")
    ft, error = a["failure_type"], a["error"] or ""
    reason = _failed_reason(gate) if gate else ""
    if final and ft is None:
        ci = bench["speedup_ci95"]
        text = f"{bench['speedup']:.2f}× faster (95% interval {ci[0]:.2f}–{ci[1]:.2f}×)."
        text += f" It also passed {rechecks} more fresh sets of hidden inputs." if rechecks else ""
        if status != "approved":
            return {"stage": 4, "mark": "kept", "title": "Waiting for a person", "text": text}
        return {"stage": 5, "mark": "kept", "title": "Kept and approved",
                "text": f"{text} Approved by {approver}." if approver else text}
    if ft is None:
        return {"stage": 3, "mark": "good", "title": "Good, but not the fastest",
                "text": f"Accurate and {bench['speedup']:.2f}× faster. Only the fastest kernel of a round moves on."
                if bench and bench.get("speedup") else "Accurate. Only the fastest kernel of a round moves on."}
    if error.startswith(FRESH_SET_FAILURE):
        return {"stage": 4, "mark": "bad", "title": "Passed once by luck",
                "text": "It passed the first set of hidden inputs, then failed a fresh one: "
                        f"{reason or 'wrong result'}."}
    if FAIL_STAGE.get(ft) == "gate" and gate:
        failed = sum(not c["passed"] for c in gate["cases"])
        title = "NaN in the wrong place" if reason.startswith("NaN positions") else "Not accurate enough"
        if not failed:
            broken = [n for n, held in (gate.get("metamorphic") or {}).items() if not held]
            return {"stage": 2, "mark": "bad", "title": "Broke a required property",
                    "text": f"The outputs did not satisfy: {', '.join(broken) or 'a metamorphic relation'}."}
        return {"stage": 2, "mark": "bad", "title": title,
                "text": f"{failed} of {len(gate['cases'])} hidden cases failed. The worst one: {reason}."}
    if ft == "sanity":
        return {"stage": 3, "mark": "bad", "title": "Too fast to be true",
                "text": "While it was being timed it did not do all of its work, so its speed was not trusted."}
    if FAIL_STAGE.get(ft) == "bench":
        slow = min((bench or {}).get("cases") or [], key=lambda c: c["speedup"], default=None)
        text = (f"It gave accurate results, but {slow['dtype']} ran at {slow['speedup']:.2f}× the speed of "
                f"{bench.get('baseline_name') or 'the original'}." if slow
                else "It was accurate, but not clearly faster.")
        return {"stage": 3, "mark": "bad", "title": "Accurate, but not faster", "text": text}
    titles = {"syntax": ("No usable code", "The reply held no Python that could be read."),
              "safety": ("Blocked as unsafe", "The code used something the safety scan does not allow."),
              "compile": ("Did not compile", "Numba could not compile it, so it never reached the tests."),
              "timeout": ("Took too long", "It ran past the sandbox time limit and was stopped.")}
    title, text = titles.get(ft, ("Crashed", "It stopped with an error while running in the sandbox."))
    return {"stage": STAGE_OF.get(FAIL_STAGE.get(ft), 1), "mark": "bad", "title": title, "text": text}


def kernel_journey(store: Store, kernels: list[dict]) -> dict | None:
    """Every kernel of one approved run and the check that stopped it. Picks the approved run
    in this store that tried the most kernels, because it shows the most checks at work."""
    approver = {d["run_id"]: (d["approver"], k["name"]) for k in kernels for d in k["dtypes"].values()}
    runs = [r for r in store.list_runs(1000) if r["id"] in approver and r["status"] == "approved"]
    picked = max(((r, store.attempts(r["id"])) for r in runs), key=lambda ra: (len(ra[1]), ra[0]["id"]), default=None)
    if picked is None or len(picked[1]) < 3:
        return None
    run, attempts = picked
    who, name = approver[run["id"]]
    m = re.search(r"passed all (\d+) fresh sets", run.get("notes") or "")
    rounds: list[dict] = []
    for a in attempts:
        if not rounds or rounds[-1]["round"] != a["round"]:
            rounds.append({"round": a["round"], "title": ROUND_TITLES[kind_of(a)], "kernels": []})
        rounds[-1]["kernels"].append({"label": round_label(a, attempts),   # the same label as on the run's own page
                                      **_outcome(a, a["id"] == run["final_attempt_id"], run["status"], who,
                                                 m[1] if m else None)})
    flat = [k for r in rounds for k in r["kernels"]]
    # Opens on the most telling one: a kernel that passed once by luck, else the one that was kept.
    first = next((k for k in flat if k["title"] == "Passed once by luck"), None) or next(
        (k for k in flat if k["mark"] == "kept"), flat[0])
    return {"run_id": run["id"], "name": name, "rounds": rounds, "count": len(flat), "selected": first,
            "stages": STAGES}


def redteam_summary() -> dict | None:
    """Mutant counts by outcome and planted bugs caught, from the saved red-team results."""
    from agneskernel.redteam.runner import load_results, mutation_totals

    results = load_results()
    if not results or not results.get("mutation"):
        return None
    totals = mutation_totals(results["mutation"])
    v, bugs = totals["verdicts"], (results.get("bugs") or {}).get("bugs") or []
    return {"total": totals["total"], "killed": totals["killed"], "within": v.get("within_tolerance", 0),
            "equivalent": v.get("equivalent", 0), "open": v.get("weakness", 0) + v.get("untriaged", 0),
            "bugs": len(bugs), "bugs_caught": sum(bool(b["caught"]) for b in bugs)}


def other_computers(kernels: list[dict]) -> list[dict]:
    """Per saved fleet file: how many of today's approved kernels were verified and faster on that computer.
    A result for a kernel that has changed since is left out."""
    sha = {(k["operator"], d): v["sha"] for k in kernels for d, v in k["dtypes"].items()}
    out = []
    for f in sorted(results_dir().glob("fleet-*.json")):
        data = json.loads(f.read_text())
        status = [r["status"] for r in data["results"] if sha.get((r["operator"], r["dtype"])) == r["kernel_sha256"]]
        if status:
            out.append({"cpu": data["worker"]["cpu"].split(",")[0], "total": len(status),
                        **{s: status.count(s) for s in ("verified", "not_faster", "failed")}})
    return out


def proof_facts(kernels: list[dict]) -> list[dict]:
    """The three facts on /proof, each {count, total, title, text}. One without saved results is left out."""
    facts, red = [], redteam_summary()
    if red and red["bugs"]:
        every = red["bugs_caught"] == red["bugs"]
        facts.append({"count": red["bugs_caught"], "total": red["bugs"], "title": "Bad kernels caught",
                      "text": "We wrote broken and cheating code on purpose. "
                              + ("Every one was stopped." if every else "Not every one was stopped.")})
    signed, folders = sum(len(k["dtypes"]) for k in kernels), len(approved_folders(approved_dir()))
    if folders:
        facts.append({"count": signed, "total": folders, "title": "Kernels signed",
                      "text": "A person approved each one. If a single letter changes, the signature stops matching."})
    for c in other_computers(kernels):
        maker = next((m for m in ("Intel", "AMD") if m in c["cpu"]), None)
        slow = "was not faster there" if c["not_faster"] == 1 else "were not faster there"
        rest = [f"{in_words(n)} {what}" for n, what in ((c["not_faster"], slow), (c["failed"], "failed a check")) if n]
        facts.append({"count": c["verified"], "total": c["total"],
                      "title": f"Also faster on an {maker} computer" if maker else f"Also faster on {c['cpu']}",
                      "text": (f"{' and '.join(rest).capitalize()}. That is why we test on each computer." if rest
                               else f"Measured on {c['cpu']}.")})
    return facts


def home_context(store: Store) -> dict:
    kernels = approved_kernels()
    cells = [d for k in kernels for d in k["dtypes"].values()]
    typical = math.exp(sum(math.log(d["speedup"]) for d in cells) / len(cells)) if cells else None   # geometric mean
    return {
        "nav": "home", "kernels": kernels, "race": race_data(kernels),
        "count_word": in_words(len(kernels)), "best": max((d["speedup"] for d in cells), default=None),
        "cores": cells[0]["cores"] if cells else None, "machines": sorted({d["machine"] for d in cells}),
        "repeats": min((d["repeats"] for d in cells), default=None),
        "dates": sorted({d["date"] for d in cells}),
        "cert": certificate_demo(kernels), "journey": kernel_journey(store, kernels),
        "red": redteam_summary(), "typical": typical, "facts": proof_facts(kernels),
        "in_words": in_words, "sizes": bool(sizes.approved_only(sizes.load())),
    }
