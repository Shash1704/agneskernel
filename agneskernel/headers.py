"""Read the `# KEY: value` header lines at the top of a kernel file.

Planted bugs (`redteam/bugs/`) and external kernels (`kernels/external/`) describe
themselves this way, e.g.

    # OPERATOR: softmax
    # BUG: forgets to subtract the row max
    # EXPECT: gate

Only the leading block of comment lines is read; parsing stops at the first line that is
not a comment, so text later in the file can never be mistaken for a header.
"""

from __future__ import annotations

import re
from pathlib import Path

_HEADER = re.compile(r"#\s*([A-Z][A-Z_]*)\s*:\s*(.*?)\s*$")


def parse_headers(text: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            break
        m = _HEADER.match(stripped)
        if m:
            headers[m.group(1)] = m.group(2)
    return headers


def read_kernel_file(path: Path, required: tuple[str, ...]) -> tuple[str, dict[str, str]]:
    """(source code, headers); raises ValueError naming any missing header."""
    code = Path(path).read_text()
    headers = parse_headers(code)
    missing = [k for k in required if not headers.get(k)]
    if missing:
        raise ValueError(f"{Path(path).name}: missing header line(s): "
                         + ", ".join(f"'# {k}: ...'" for k in missing))
    return code, headers
