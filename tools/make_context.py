"""Build a context pack for a teammate who works in ChatGPT or Gemini (no repo access).

    python tools/make_context.py saachi        -> context/saachi.txt
    python tools/make_context.py --agents      -> rewrite AGENTS.md and GEMINI.md

A pack holds the person's add-on menu (tools/context_roles.yaml), EXTENDING.md,
agneskernel/types.py, complete example files, and CLAUDE.md sections 2, 5, 6 and 10.
The saachi pack also lists every existing planted bug (from its headers) and the latest
surviving mutants with their triage, so her additions don't repeat ours and can aim at
the gaps.

Safety: secrets and data files are never included (.env, *.db, *.npy, context/), and a
pack over 60 KB is refused rather than silently truncated.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as `python tools/make_context.py`: make the package importable
    sys.path.insert(0, str(ROOT))
MAX_BYTES = 60_000
FORBIDDEN = re.compile(r"(^|/)(\.env[^/]*|context/.*)$|\.(db|npy|npz|sqlite3|pem)$")
PACK_SECTIONS = (2, 5, 6, 10)
AGENT_SECTIONS = range(1, 8)


def claude_sections(text: str) -> dict[int, str]:
    """Split CLAUDE.md on its '## N. Title' headings."""
    parts = re.split(r"(?m)^(?=## \d+\. )", text)
    out = {}
    for p in parts:
        m = re.match(r"## (\d+)\. ", p)
        if m:
            out[int(m.group(1))] = p.rstrip() + "\n"
    return out


def _file_block(rel: str) -> str:
    if FORBIDDEN.search(rel):
        raise ValueError(f"refusing to put {rel} in a context pack")
    return f"===== FILE: {rel} =====\n{(ROOT / rel).read_text().rstrip()}\n"


def bug_headers() -> str:
    from agneskernel.headers import parse_headers

    lines = []
    for p in sorted((ROOT / "agneskernel" / "redteam" / "bugs").glob("*.py")):
        h = parse_headers(p.read_text())  # joins multi-line BUG descriptions
        lines.append(f"{p.name}: " + " | ".join(f"{k}: {v}" for k, v in h.items()))
    return "\n".join(lines) or "(none yet)"


def surviving_mutants() -> str:
    """From the last `cli redteam` run (agneskernel/redteam/latest.json), with each verdict."""
    import json

    path = ROOT / "agneskernel" / "redteam" / "latest.json"
    if not path.exists():
        return "(no red-team results yet: run `python -m agneskernel.cli redteam`)"
    mutation = json.loads(path.read_text()).get("mutation") or {}
    lines = [f"{op}: {m['killed']}/{m['total']} mutants killed" for op, m in sorted(mutation.items())]
    for _op, m in sorted(mutation.items()):
        for sv in m["survivors"]:
            lines.append(f"- {sv['id']} [{sv['verdict'] or 'untriaged'}] {sv['description']}: "
                         f"{(sv['reason'] or '').strip()}")
    return "\n".join(lines) or "(none)"


def build_pack(role: str) -> str:
    roles = yaml.safe_load((ROOT / "tools" / "context_roles.yaml").read_text())
    if role not in roles:
        raise SystemExit(f"Unknown role '{role}'. Roles: {', '.join(roles)}")
    r = roles[role]
    sections = claude_sections((ROOT / "CLAUDE.md").read_text())
    out = [
        f"AgnesKernel context pack for {role} (working in {r['model']}).",
        "You cannot see the repo. Everything you need is below. Deliver NEW FILES ONLY, in the folders named "
        "in your menu, each as a complete file with its path. Never ask for or include API keys.",
        "\n## Your add-on menu\n" + "\n".join(f"- {m}" for m in r["menu"]),
    ]
    if r.get("list_bug_headers"):
        out.append("\n## Planted bugs that already exist (do not repeat)\n" + bug_headers())
        out.append("\n## Surviving mutants (automatic one-place changes the gate did not reject)\n"
                   + surviving_mutants())
    out.append("\n## Project brief (from CLAUDE.md)\n" + "\n".join(sections[n] for n in PACK_SECTIONS if n in sections))
    out.append(_file_block("EXTENDING.md"))
    out.append(_file_block("agneskernel/types.py"))
    out.extend(_file_block(e) for e in r["examples"])
    pack = "\n".join(out)
    size = len(pack.encode())
    if size > MAX_BYTES:
        raise SystemExit(f"Pack for {role} is {size} bytes, over the {MAX_BYTES} limit. Trim its examples.")
    return pack


def agent_file(tool: str) -> str:
    sections = claude_sections((ROOT / "CLAUDE.md").read_text())
    body = "\n".join(sections[n] for n in AGENT_SECTIONS if n in sections)
    return (f"# AgnesKernel instructions for {tool}\n\n"
            "> Generated from CLAUDE.md sections 1-7 by `python tools/make_context.py --agents`. "
            "Do not edit by hand: edit CLAUDE.md and regenerate.\n\n" + body)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("role", nargs="?", help="saachi, yash or vanshika")
    ap.add_argument("--agents", action="store_true", help="regenerate AGENTS.md and GEMINI.md")
    args = ap.parse_args(argv)
    if args.agents:
        (ROOT / "AGENTS.md").write_text(agent_file("Codex and other agents (AGENTS.md)"))
        (ROOT / "GEMINI.md").write_text(agent_file("Gemini"))
        print("wrote AGENTS.md and GEMINI.md")
    if args.role:
        pack = build_pack(args.role)
        out = ROOT / "context" / f"{args.role}.txt"
        out.parent.mkdir(exist_ok=True)
        out.write_text(pack)
        print(f"wrote {out.relative_to(ROOT)} ({len(pack.encode()):,} bytes)")
    if not (args.agents or args.role):
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
