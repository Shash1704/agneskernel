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


_CONTINUATION = re.compile(r"#(\s+)(\S.*?)\s*$")


def parse_headers(text: str) -> dict[str, str]:
    """A value may continue on the following comment lines when their text starts in the
    same column as the value (any other comment line ends it):

        # BUG: remembers its last answers in a module-level dict keyed by shape and two corner
        #      values, and hands back the stored array
    """
    headers: dict[str, str] = {}
    last: str | None = None
    value_col = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            last = None
            continue
        if not stripped.startswith("#"):
            break
        m = _HEADER.match(stripped)
        if m:
            last, value_col = m.group(1), m.start(2)
            headers[last] = m.group(2)
            continue
        cont = _CONTINUATION.match(stripped)
        if cont and last and cont.start(2) == value_col:
            headers[last] = f"{headers[last]} {cont.group(2)}".strip()
        else:
            last = None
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
