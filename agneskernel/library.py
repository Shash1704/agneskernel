"""Use an approved kernel in your own program:

    from agneskernel.library import load
    softmax = load("softmax")
    y = softmax(x)

`load` refuses a kernel whose certificate does not check out, exactly as `cli verify-cert` does: signed with
keys/public.pem, unchanged since, and approved for today's definition of the operator. Calls then go to the
kernel only where there is evidence for it. Everything else goes to the reference (NumPy or SciPy), so the
answer is always the operator's answer: a number type nobody approved a kernel for, another number of
dimensions than was tested, or an array too small for the kernel to be faster (sizes.py).
`softmax.choose(x)` says which one a call would use, and why.

The kernel runs inside your program with your rights, not in the sandbox: that is what an approval is for.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

from agneskernel import sizes
from agneskernel.certify import _spec_hashes, approved_dir, sha256_text, shown, verify_dir
from agneskernel.registry import Operator, get_operator
from agneskernel.roofline import machine_name
from agneskernel.safety import scan


class NotApproved(ValueError):
    """There is no approved kernel, or its certificate does not check out."""


@dataclass(frozen=True)
class _Kernel:
    run: Callable[..., np.ndarray]
    min_bytes: int | None       # below this it is not clearly faster; None = not measured on this machine


def _kinds(args: tuple) -> tuple:
    """What the certificate's test inputs looked like, per argument: a plain array (a masked array or
    np.matrix has rules of its own), its dimensions, float or integer, in this machine's byte order."""
    return tuple((type(a), a.ndim, a.dtype.kind, a.dtype.isnative) if isinstance(a, np.ndarray) else "number"
                 for a in args)


def _load_kernel(op: Operator, folder: Path) -> _Kernel:
    check = verify_dir(folder)
    if not check.ok:
        raise NotApproved(f"{shown(folder)}: {'; '.join(check.problems)}")
    cert = json.loads((folder / "certificate.json").read_text(encoding="utf-8"))["certificate"]
    code = (folder / "kernel.py").read_bytes().decode("utf-8")
    if sha256_text(code) != cert["kernel_sha256"]:      # what runs is what was checked, not a second reading
        raise NotApproved(f"{shown(folder)}: kernel.py changed while it was being loaded")
    if (cert["spec_sha256"], cert["operator_module_sha256"]) != _spec_hashes(op.spec.name):
        raise NotApproved(f"{shown(folder)}: the definition of {op.spec.name} changed since this kernel was approved")
    if not (safe := scan(code, op.spec)).ok:
        raise NotApproved(f"{shown(folder)}: {'; '.join(safe.reasons)}")
    module = ModuleType(f"agneskernel_approved_{op.spec.name}_{folder.name}")
    module.__file__ = str(folder / "kernel.py")
    exec(compile(code, module.__file__, "exec"), module.__dict__)
    measured = sizes.load()
    here = measured.find(op.spec.name, folder.name, cert["kernel_sha256"]) if (
        measured and measured.machine == machine_name()) else None
    start = here.faster_from if here else None
    return _Kernel(module.kernel, None if here is None else start.bytes_moved if start else 2**63)


class FastOperator:
    """An operator that uses its approved kernels where they are known to be right and faster."""

    def __init__(self, op: Operator, kernels: dict[str, _Kernel]) -> None:
        self.name, self._op, self._kernels = op.spec.name, op, kernels
        example = op.module.make_cases(np.dtype(op.spec.dtypes[0]), tuple(min(op.spec.shapes, key=np.prod)),
                                       np.random.default_rng(0))[0]
        self._tested = _kinds(example.args)

    def choose(self, *args) -> tuple[str, str]:
        """("kernel" or "reference", why) for these arguments."""
        dtypes = {a.dtype.name for a in args if isinstance(a, np.ndarray) and a.dtype.kind == "f"}
        kernel = self._kernels.get(next(iter(dtypes))) if len(dtypes) == 1 else None
        if kernel is None:
            return "reference", f"no approved kernel for {' and '.join(sorted(dtypes)) or 'these inputs'}"
        if _kinds(args) != self._tested or any(isinstance(a, np.ndarray) and a.size == 0 for a in args):
            return "reference", "the kernel was not tested on inputs of this kind"
        if kernel.min_bytes is None:
            return "kernel", "approved; the size from which it is faster was not measured on this machine"
        if self._op.module.bytes_moved(*args) < kernel.min_bytes:
            return "reference", "the array is too small for the kernel to be clearly faster"
        return "kernel", "approved, and measured as clearly faster at this size"

    def __call__(self, *args) -> np.ndarray:
        if self.choose(*args)[0] == "reference":
            return self._op.module.reference(*args)
        dtype = next(a.dtype.name for a in args if isinstance(a, np.ndarray) and a.dtype.kind == "f")
        return self._kernels[dtype].run(*args)


def load(operator: str) -> FastOperator:
    """The operator with every approved kernel it has. Raises NotApproved if it has none, or if any of
    them fails its certificate check: a tampered kernel is an alarm, not a reason to quietly use another."""
    op = get_operator(operator)
    folders = sorted(p for p in (approved_dir() / operator).glob("*") if p.name in op.spec.dtypes)
    if not folders:
        raise NotApproved(f"There is no approved kernel for {operator}.")
    return FastOperator(op, {f.name: _load_kernel(op, f) for f in folders})
