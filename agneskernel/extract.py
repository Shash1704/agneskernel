"""Pull the Python code block out of a model reply.

Models sometimes add prose or several blocks. We prefer a ```python block that defines
`def kernel`, then any ```python block, then any untagged ``` block. Models also sometimes
open a block and never close it (seen live with agnes-3.0-flash): we then take everything
after the opening fence. Being lenient here is safe because the safety scan, sandbox and
gate still judge the code. If nothing is found the attempt fails with type "syntax".
"""

from __future__ import annotations

import re

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_DEFINES_KERNEL = re.compile(r"^def\s+kernel\s*\(", re.MULTILINE)
_UNCLOSED = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\r?\n(.*)\Z", re.DOTALL | re.IGNORECASE)


class ExtractError(ValueError):
    pass


def extract_code(reply: str) -> str:
    blocks = [(lang.lower(), body) for lang, body in _FENCE.findall(reply)]
    python_blocks = [b for lang, b in blocks if lang in ("python", "py", "python3")]
    plain_blocks = [b for lang, b in blocks if lang == ""]

    for pool in (python_blocks, plain_blocks):
        with_kernel = [b for b in pool if _DEFINES_KERNEL.search(b)]
        if with_kernel:
            return with_kernel[0].strip() + "\n"
    if python_blocks:
        return python_blocks[0].strip() + "\n"
    # Odd number of fences: the last block was opened but never closed.
    if reply.count("```") % 2 == 1:
        tail = _UNCLOSED.search(reply[reply.rfind("```"):])
        if tail and _DEFINES_KERNEL.search(tail.group(1)):
            return tail.group(1).strip() + "\n"
    raise ExtractError("No ```python code block found in the model reply.")
