# Security

AgnesKernel runs code written by an AI model and then asks a person to trust it. This page says what protects
you, where it is in the code, which test checks it, and **what it does not protect against**. Last checked
25 December 2026.

**In one line:** the checks are strong against wrong, careless or cheating kernels. On macOS the system also keeps a kernel
away from your files and the network; on Linux and Windows it does not. Do not run kernels from strangers on a machine
you care about.

- [What we defend against](#what-we-defend-against)
- [What is enforced](#what-is-enforced)
- [What we found by attacking it](#what-we-found-by-attacking-it)
- [Known gaps](#known-gaps)
- [Before a demo or a shared network](#before-a-demo-or-a-shared-network)
- [Reporting a problem](#reporting-a-problem)

## What we defend against

| Who or what | What could go wrong | Main defence |
|---|---|---|
| A kernel from the model | wrong answers, crashes, endless loops | sandbox, accuracy gate |
| A kernel that games the checks | hardcoded or remembered answers, a slowed-down baseline | hidden inputs, sanity checks, safety scan |
| A kernel that reaches outside | reading `.env`, running commands | safety scan, no secrets in the sandbox |
| Someone editing an approved kernel | a changed kernel keeps its "approved" label | signed certificates, kernel gate on GitHub |
| Someone on the same Wi-Fi | approving runs, submitting code | read-only access for other machines, fleet token |
| A website open in your browser | pressing our buttons for you | origin check |
| The API key leaking | logs, pages, commits, the model | redaction, kept out of the sandbox and browser |

**Out of scope:** someone who already controls this laptop or its user account, and flaws in Python, NumPy, Numba or
the operating system.

## What is enforced

"Level" is what the protection rests on: **static** (code is read, not run), **process** (a separate process),
**OS** (the operating system enforces it), **crypto** (a signature), **app** (a check in our own code).

### Running model-written code

| ID | What is enforced | Level | Where | Tests |
|---|---|---|---|---|
| CORE-01 | Only `numpy`, `numba` and `math` can be imported, and only as `module.name`. Their submodules are refused, except `numpy.linalg`, `numba.types` and `numba.typed`. From `numba`, only a short list such as `njit` and `prange`. | static | `safety.py` | `security/test_core_security.py`, `security/test_scan_bypasses.py`, `test_safety.py` |
| CORE-02 | No `open`, `eval`, `exec`, `getattr` and similar; no private or `__dunder__` names; no frame attributes; no `match` statements; no NumPy file access; no `fastmath`; no classes; no invisible characters or encodings other than UTF-8. On arrays and other objects, only a list of ordinary attributes such as `.shape` and `.sum`. | static | `safety.py` | same, plus `test_r9_secrets.py` |
| CORE-03 | A kernel cannot change NumPy or Numba: assigning to their attributes is refused. | static | `safety.py` | `security/test_core_security.py` |
| CORE-16 | A Numba decorator gets only plain settings. A signature written as text is refused, both by the scan and when the kernel runs, because Numba executes such text as Python. So are Numba types that call C functions. | static, process | `numba_args.py`, `sandbox.py` (`GUARDS`) | `security/test_scan_bypasses.py` |
| CORE-04 | Kernels run in a separate `python -I` process, in a temporary folder, with a time limit. | process | `sandbox.py`, `bench.py` | `test_sandbox.py` |
| CORE-05 | That process gets five environment variables and nothing else, so no API key or token. | process | `sandbox.py` (`minimal_env`) | `security/test_core_security.py`, `test_sandbox.py` |
| CORE-06 | Memory (4 GB) and CPU-time limits. **Linux only.** | OS | `sandbox.py` (`_limits`) | `security/test_isolation.py` (runs on GitHub) |
| CORE-09 | On macOS, the system's own sandbox stops a kernel that got past the scan from reading your files, writing outside its folder, using the network or starting programs. **macOS only.** | OS | `sandbox.py` (`confine`) | `security/test_isolation.py` |
| CORE-07 | Output files are loaded without pickle, so a forged one cannot run code in our process. | app | `sandbox.py` | `security/test_core_security.py` |
| CORE-08 | A kernel may not change its inputs or return them as its answer. A faulty kernel fails one attempt and never stops the whole run. | app | `sandbox.py` | `test_redteam.py`, `security/test_scan_bypasses.py` |

### Honest results

| ID | What is enforced | Level | Where | Tests |
|---|---|---|---|---|
| CORE-10 | Inputs are new and random for each run, generated from a seed the model never sees. The correct answers are computed outside the sandbox. | process | `inputs.py`, `pipeline.py` | `test_gate.py`, `test_redteam.py` |
| CORE-11 | An accepted kernel is checked again on 12 more fresh input sets before a person sees it. | app | `pipeline.py` (`recheck`) | `test_recheck.py` |
| CORE-12 | A speed beyond what this machine can reach is rejected (roofline check). | app | `bench.py`, `roofline.py` | `test_redteam.py`, `test_stats_roofline.py` |
| CORE-13 | After timing, the kernel runs on inputs it has never seen. If it is over 1.5× slower there, it was reusing answers and is rejected. Our approved kernels measure 0.95–1.11. | app | `bench.py` | `security/test_core_security.py` |
| CORE-17 | Every hidden input is run twice, and the first answer is overwritten in between. The two answers must be identical, which catches race conditions and stored results. | app | `sandbox.py` | `security/test_scan_bypasses.py`, `test_redteam.py` |
| CORE-18 | Small hidden inputs also run with index checking, so a kernel that reads or writes outside an array is rejected even if its answers are right. | app | `pipeline.py` (`check_bounds`) | `security/test_scan_bypasses.py`, `test_redteam.py` |
| CORE-19 | Answers are checked during the benchmark too: 64 random values of every timed call and one full comparison at the end. | app | `bench.py` | `security/test_scan_bypasses.py`, `test_redteam.py` |
| CORE-14 | A speedup is never shown for a kernel that failed the accuracy gate or a sanity check. | app | `pipeline.py`, `results.py` | `test_board.py`, `test_recheck.py` |
| CORE-15 | 50 planted bugs must each be caught at their expected stage. | app | `redteam/bugs/` | `test_redteam.py` |

### Approval and certificates

| ID | What is enforced | Level | Where | Tests |
|---|---|---|---|---|
| CORE-20 | Each approved kernel has an Ed25519-signed certificate holding its SHA-256, the evidence and the approver's name. | crypto | `certify.py` | `test_certify.py` |
| CORE-21 | A changed, unsigned, moved or re-signed kernel fails, and is **not run**. | crypto | `certify.py`, `verify.py` | `test_certify.py` |
| CORE-22 | The private key is readable only by its owner and ignored by git. | OS | `certify.py` (`keygen`) | `test_certify.py` |
| CORE-23 | GitHub checks every certificate and re-tests every approved kernel's accuracy on each push and pull request, with a read-only token and no secrets. | crypto | `.github/workflows/kernel-gate.yml` | the workflow itself |
| CORE-27 | `cli verify` fails a kernel whose operator definition (tolerances, hidden cases) changed after it was approved. | crypto | `verify.py` | `security/test_isolation.py` |
| CORE-28 | An approval counts only for the kernel that was on the reviewer's screen. If the kernel changed since, the page asks for a reload. | app | `server.py`, `store.py` (`decide`) | `test_edit.py` |
| CORE-29 | `agneskernel.library` refuses a kernel whose certificate, code or operator definition does not check out. | crypto | `library.py` | `test_library.py` |
| CORE-24 | The front page leaves out any kernel whose certificate does not check out. | crypto | `home.py` | `test_home.py` |
| CORE-25 | `cli demo` works on copies, so nothing done on stage can replace a signed kernel. | app | `demo.py` | `test_demo.py` |
| CORE-26 | Approving needs a name. Replacing another run's approved kernel needs a second confirmation that names both runs and speeds, and covers only the kernel it showed. `cli certify` asks for `--replace`. | app | `server.py` (`replacement`) | `test_certify.py` |

### Secrets

| ID | What is enforced | Level | Where | Tests |
|---|---|---|---|---|
| CORE-30 | The key, long pieces of it and anything key-shaped are removed from errors and model replies before they are stored or shown. | app | `redact.py`, `store.py`, `server.py` | `test_r9_secrets.py` |
| CORE-31 | No page or API reply contains the key. | app | `server.py` | `test_server.py`, `test_r9_secrets.py` |
| CORE-32 | `.env`, private keys, databases and arrays are ignored by git. `demo/demo.db` is the one exception and refuses key-like text when built. | app | `.gitignore`, `demo.py` | `test_certify.py`, `test_demo.py` |

### Web app and fleet

| ID | What is enforced | Level | Where | Tests |
|---|---|---|---|---|
| CORE-40 | Other machines can read pages, but only this laptop can start, edit, approve or reject. | app | `fleet/coordinator.py` (`LanGuard`) | `test_fleet.py` |
| CORE-41 | Requests that change something are refused if they come from another website, including one that points its name at this laptop. | app | `LanGuard` | `test_fleet.py` |
| CORE-42 | Fleet workers need a random token, compared in constant time and never sent through a redirect. | app | `coordinator.py`, `worker.py` | `test_fleet.py` |
| CORE-43 | A worker checks the certificate with its **own** public key before running anything. | crypto | `fleet/protocol.py` | `test_fleet.py` |
| CORE-44 | Results from other machines are strictly validated, limited to 1 MB, and a job accepts one answer from the worker that holds it. | app | `protocol.py`, `coordinator.py` | `test_fleet.py` |
| CORE-46 | Pages cannot be shown inside another site's frame, and load from and talk to this server only. | app | `coordinator.py` (`SECURITY_HEADERS`) | `security/test_isolation.py` |
| CORE-47 | Code typed on the "Break it" page gets the same safety scan and sandbox as model code. Only this laptop can check or repair there, nothing is stored or approved, and code is shown as text, never as HTML. | app + sandbox | `server.py`, `lab.py`, `lab.html` | `test_lab.py` |
| CORE-48 | The backup writer is only ever a model on this computer: any other address is refused, no proxy or redirect is followed, and the Agnes key is not sent. It is used only when someone picks it, its kernels are labelled "(local)" in runs, on the board and on certificates, and they pass the same checks. | app | `local_client.py`, `server.py`, `certify.py` | `test_local_backup.py` |
| CORE-45 | Text from workers is escaped before it reaches a page. | app | templates | `test_fleet.py` |

## What we found by attacking it

We tried to break our own checks. **Every attack below worked until we closed it: 1 and 2 on 23 December 2026, the rest on
25 December.**

1. **Escaping through Numba (CORE-01 to 03).** Importing `numba` was allowed, and its internals import `tempfile`,
   which holds `os`. A kernel could run any command and read any file. The same hole allowed faking a speedup:
   replacing `np.exp` with a slower version made one kernel show 12.47× instead of 4.14×, unflagged. The scan now
   allows only what kernels really use.
2. **Remembering the last answer (CORE-13).** The benchmark repeats one input, so a GELU kernel that saved its last
   answer showed 41.97× and looked possible. It now measures about 70× slower on new inputs and is rejected.
3. **Relying on the scan alone (CORE-09).** Code placed straight in the sandbox could read a project file, list the home
   folder, write a file elsewhere, open a network connection and run a program. All five are now refused on macOS. The
   tests also run each attack with the protection off, to show that it is a real one.
4. **Hiding code from the scan (CORE-02).** A first line such as `# coding: utf-7` made Python read the file differently from the
   scan, so the scan approved a harmless comment and Python ran a command.
5. **Code inside a Numba signature (CORE-16).** Numba runs a signature given as text as Python. The scan saw only a string.
   A related trick, `numba.types.ExternalFunction`, called C functions directly.
6. **Wrong answers only while timed (CORE-19).** A stencil kernel that did a quarter of the work on every timed call showed 4.33×
   and was accepted, because the benchmark never looked at the answers.
7. **Approving a kernel nobody had seen (CORE-28).** An old browser tab could approve a kernel that had been edited since, and an
   edit that finished late could undo an approval.

We ran the new checks on every kernel we have recorded, 266 in all. All approved ones still pass. The few that no longer do
use private NumPy functions, attributes that arrays do not have, or were accepted under older, looser accuracy rules.
We have no sign that a past result used any of these tricks. Attacks 1, 2, 4, 5 and 6 are now planted bugs and the others
have tests, so a change that reopens a hole fails.

## Known gaps

Most serious first.

1. **On Linux and Windows there is no file or network protection.** A kernel that gets past the scan runs with the user's own
   rights there. The scan has been bypassed several times (see above), so assume it can be again. A container or a separate user account
   would fix this. On macOS the sandbox still lets a kernel read system files, and Apple calls the tool we use
   (`sandbox-exec`) deprecated, though it works on macOS 26. If it cannot start, kernels run without it; `cli run` prints
   which protection was used.
2. **On macOS there are no memory or CPU-time limits**, only the time limit.
3. **Compiled Numba code does not check array bounds.** We check indices on small inputs only (up to 70,000 values), in a
   separate run without compiling. A kernel that goes out of bounds only on larger arrays can still corrupt memory in its own
   process. In the benchmark, that process also times NumPy.
4. **A pull request can bring its own key.** The GitHub check trusts `keys/public.pem` from the same change, so someone
   who replaces that file *and* re-signs the kernels passes. Treat any change to `keys/` or `.github/` as needing a
   careful look. `main` has no branch protection, so a failed check does not stop a merge or a direct push.
5. **An old certificate stays valid.** Putting back an earlier signed kernel for the same operator passes. Certificates
   do not expire and there is no list of revoked ones.
6. **The approver's name is typed, not proven.** The app has no login, so anyone at this laptop can approve under any
   name.
7. **The signing key has no password.** Anyone who copies `.keys/private.pem` can sign.
8. **Reading pages is open to everyone on the network** when the server listens there.
9. **The fleet uses plain HTTP**, so others on the network could see the token. Results are claims by each machine and
   are not signed.
10. **Dependencies are pinned by version, not by content.** `constraints.txt` fixes every version and GitHub Actions are fixed
    to exact commits, but package files are not checked against known hashes.
11. **Redaction knows our API key's format.** Other private text in an error could still be stored or sent to the model.
    Errors from kernels do go into repair prompts, so a kernel could try to steer the model. What comes back still has
    to pass every check.
12. **`agneskernel.library` runs a kernel in your own program**, without the sandbox and with your rights. The certificate is
    what you rely on there. An installed copy brings our public key with it, so it shows that the kernels are the ones we
    signed only if you got the package from us.
13. **The backup model is a download we did not check** beyond Ollama's own checksum. Its code is treated like any other
    model's: untrusted until it passes.
14. **Passing is evidence, not proof.** A kernel that fails very rarely can pass every fresh input set.

## Before a demo or a shared network

- Use `cli demo`, not the real data.
- Listen on this laptop only (the default). Use `--host 0.0.0.0` only for the fleet, on a network you trust.
- Make `.env` readable only by you:

```bash
chmod 600 .env
```

- If the API key may have leaked, replace it on the Agnes platform first, then clean up.

Run only the security tests:

```bash
.venv/bin/python -m pytest -m security -q
```

## Reporting a problem

Tell the team lead directly rather than opening a public issue, and include the kernel or request that shows the
problem. The best report is a new file for `agneskernel/redteam/bugs/`: see [EXTENDING.md](EXTENDING.md).

## Who reviewed this

The three security reviews planned for teammates (sandbox; gate, certificates and GitHub; web, fleet and secrets) were done by
the core team with Claude, the assistant that also wrote most of the code. **They are not independent**, so they can share
its blind spots. Outside findings are still welcome.
