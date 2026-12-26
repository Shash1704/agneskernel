# Extending AgnesKernel

AgnesKernel is complete without any add-on. Add-ons go **on top**, as new files in the
folders below. Do not edit core files (anything not listed here); if you think core needs
a change, say so in your PR and Shashwat will make it.

Every add-on arrives as a pull request. It is checked with `pytest -q` and `ruff check`,
plus these rules:
- Only the folders below are touched.
- No `fastmath`, no new dependencies, no secrets, no hard-coded test values.
- Kernels use only `numpy`, `numba` and `math`.
- Say "verified within tolerance on the test suite", never "proven".

An add-on that fails its own tests is left out. It is never "fixed" by weakening a check.

## 1. A new operator: `agneskernel/specs/<name>.yaml` + `agneskernel/operators/<name>.py`

Two files with the same name. `registry.py` finds them automatically, and then
`python -m agneskernel.cli run <name>` works.

The quickest start, for an elementwise or row-wise operator, writes both files for you:

```bash
python -m agneskernel.cli new-op swish --expr "x / (1.0 + np.exp(-x))" --flops 4
```

Then add operator-specific edge cases, `RELATIONS` and `exact()` to the module by hand.
Worked examples: `operators/gelu.py` (elementwise), `operators/layernorm.py` and
`operators/rmsnorm.py` (row-wise), `operators/softmax.py`. If a spec has a mistake, loading
it says which key and how to fix it (e.g. "unknown key `tolerance`; did you mean `tolerances`?").

The spec (copy `specs/softmax.yaml`):

```yaml
name: <name>
reference: agneskernel.operators.<name>:reference
signature: "def kernel(x: np.ndarray) -> np.ndarray"   # must equal SIGNATURE in the module
description: "One sentence for the model."
dtypes: [float32, float64]
shapes: [[1, 7], [64, 1023], [512, 4096]]               # the operator decides what a shape means
tolerances:
  float32: {rtol: 1.0e-5, atol: 1.0e-6}
  float64: {rtol: 1.0e-10, atol: 1.0e-12}
allowed_backends: [numba]
```

The module must export exactly (copy `operators/softmax.py`):

| Name | What it is |
|---|---|
| `SIGNATURE` | The kernel signature, the same string as in the spec. |
| `reference(*args)` | Ground truth **and** benchmark baseline: the fastest standard way to compute it (vectorized NumPy, or `scipy` where that is what people really use, e.g. `scipy.sparse` for CSR). Never a Python loop, never a deliberately slow version. Self-contained: `numpy` and `math` at module level; import anything else (`scipy`) inside the function, because its source is copied into the sandbox and shown to the model. |
| `make_cases(dtype, shape, rng)` | A list of `Case(name, args)`: named edge cases built **only** from `rng`. The **first** case is also the benchmark input, so make it an ordinary input. Names must be unique. |
| `bytes_moved(*args)` | Minimum bytes read plus written (used for roofline and sanity checks). |
| `flops(*args)` | Floating-point operations (used for the roofline). |
| `RELATIONS` (optional) | Metamorphic relations (section 3). |
| `exact(*args)` (optional) | The same operator in `mpmath` (object array of `mpf`). Used as the higher-precision answer for small float64 cases on machines without a wider long double (Apple Silicon, Windows). Without it, those cases get a tolerance check only, and the report says so. |
| `error_scale(*args)` (optional) | For operators built from sums that can cancel (SpMM, matmul): the size of the terms each output is made of, e.g. `abs(A) @ abs(B)`. ULPs are then measured at that size, since no summation order can promise a few ULPs of a tiny cancelled result. |

How accuracy is judged (M12): the kernel's worst error in ULPs, measured against a
higher-precision answer, must be at most `ulp_k` x max(the reference's own worst error,
`ulp_floor`). Defaults are 2 and 1; set them in the spec only with a reason written next
to them (see `softmax.yaml`). The float64 reference run in `np.longdouble` is used as that
answer when the machine has a wider long double; if your reference library silently
computes in float64 (`scipy.sparse` does), it returns float64 and the gate notices.

Run `python -c "from agneskernel.registry import discover; print(discover())"`. Your
operator must be in the first list, with no entry in the problems dict.

## 2. A planted bug: `agneskernel/redteam/bugs/<operator>_<what>.py`

A broken kernel that the checks must catch. Start it with header lines:

```python
# OPERATOR: softmax
# BUG: forgets to subtract the row max, so exp() overflows to inf on large inputs
#      (a longer description continues on lines whose text lines up with the first)
# EXPECT: gate
```

`EXPECT` is one of:
- `safety`: the static scan rejects it before it runs.
- `gate`: it runs, but the sandbox, the accuracy gate or a property check fails it.
- `sanity`: it passes the gate, but the benchmark finds that it is not doing its work: impossibly
  fast, much slower on new inputs, or wrong answers while it is being timed.

Name the file `<operator>_<what>.py`. `tests/test_redteam.py` runs every bug, and
`python -m agneskernel.cli redteam` shows the result (also on `/redteam`). A bug caught at
the wrong stage fails: it tells us nothing about the stage it was meant for. Before you
add one, read the existing bugs and the surviving mutants (both are in your context pack):
a bug aimed at a surviving mutant's gap is worth more than another variant of a caught one.

## 3. A metamorphic relation: `RELATIONS` in an operator module

A property that must hold without any reference, for example
`softmax(x + c) == softmax(x)`. Add a `Relation` (see `agneskernel/types.py`):
- `inputs(args, rng)` returns a list of extra argument tuples to run the kernel on.
- `check(args, outs)` returns `(got, expected)`. Here `outs[0]` is the kernel on the
  original input and `outs[i]` is the kernel on the i-th extra input.
- `exact=True` means bit-for-bit equality. Use it only when it is truly exact: scaling by
  2, a permutation that keeps the memory layout. Mind summation order.

The reference must satisfy every relation (this is tested). The gate runs every relation on
the hidden cases (all small shapes, plus the first case of the largest shape) and fails a kernel
that breaks one, naming it. Non-exact relations are judged with the same accuracy rule as the
gate (see `agneskernel/metamorphic.py`).

## 4. Extra tests: `tests/extra/test_*.py`

Collected by pytest automatically. Good candidates:
- Property tests with `hypothesis`.
- Differential tests: write an **independent** reference (from a different model or a
  textbook) and compare it with ours. A disagreement is a bug to investigate, not noise.

See `tests/extra/test_example_softmax_properties.py`.

## 5. An external kernel: `kernels/external/<source>/<operator>.py`

A kernel written outside Agnes (by hand, ChatGPT or Gemini). Start it with:

```python
# OPERATOR: softmax
# SOURCE: chatgpt          # same as the folder name
# AUTHOR: <your name>
# MODEL: <model, or hand-written>
```

It must define `kernel` with the operator's signature and follow the kernel rules: only `numpy`, `numba` and `math`; no
classes; decorators without a type signature; the same answer every time for the same input; indices inside their arrays. It goes
through exactly the same safety scan and hidden-input gate as Agnes kernels; the test
suite checks every file here. `cli verify-external` (M14) adds the benchmark and saves the
results to `results/external.json`, so the kernel appears on the results board (`/board`,
M11) next to Agnes's, with source = your folder name. See `kernels/external/example/softmax.py`.

## 6. UI polish: `agneskernel/static/theme.css` and `agneskernel/templates/partials/*.html`

- `theme.css` is inlined after the built-in styles on every page, including the GitHub
  Pages snapshot. Override the colour variables in `:root { ... }` (the site is dark:
  orange = the kernel or a win, pink = slower or a problem spot). It must not contain
  `</`.
- Every `partials/*.html` is included at the end of every page, in file-name order.

See the footnote example: `partials/footnote.html`, styled by `.site-footnote` in `theme.css`.

## 7. Team documents: `docs/team/`

The deck, video script, Q&A, technical report and threats-to-validity note. **Do not touch
the rest of `docs/`**: it is the generated GitHub Pages snapshot.

## 8. Security handoffs: `handoff/security_<name>.md`

Format and process: CLAUDE.md section 10. Handoffs are reviewed item by item. Nothing in
them is applied automatically.

## 9. Your laptop in the fleet: `cli worker`

No files to add. Update your checkout (`git pull`), join the same Wi-Fi as the demo laptop and run the
command Shashwat sends you (from `cli fleet-token`; it contains a password, so do not post it):

    .venv/bin/python -m agneskernel.cli worker --server http://<lan-ip>:8000 --token=<token> --name "Your name"

Your laptop appears as a column on `/fleet`. No API key is needed. On Windows, run it inside WSL2. Plug
the charger in and close other programs, because it also measures speed. No network? Run
`.venv/bin/python -m agneskernel.cli fleet-run --out result.json` and send Shashwat the file.

## Context packs

Teammates working in ChatGPT or Gemini can't see the repo. Shashwat generates a pack per
person:

```bash
python tools/make_context.py saachi     # or yash, vanshika -> context/<role>.txt
```

Paste the pack into the chat before asking for an add-on.
