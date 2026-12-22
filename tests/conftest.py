"""Shared test setup.

No test talks to the real Agnes API, so the request throttle (--max-rpm) is switched off
for the suite: otherwise every fake reply after the first would wait 2 s. The throttle
itself is tested with its own settings in test_max_rpm.py.
"""

import os

os.environ["AGNES_MAX_RPM"] = "0"

# M16: most tests script one fake reply per round. Best-of-N and the memory have their own tests.
os.environ["AGNES_CANDIDATES"] = "1"
os.environ["AGNES_MEMORY"] = "0"
os.environ["AGNES_RECHECKS"] = "0"     # 12 more gate runs per accepted kernel: tested in test_recheck.py

# M14: no test may sign with, or write next to, the real keys and approved kernels.
# Tests that need a key create one in their own tmp folder (see test_certify.py).
_scratch = __import__("tempfile").mkdtemp(prefix="agnes-test-certs-")
os.environ["AGNES_SIGNING_KEY"] = os.path.join(_scratch, "no-key", "private.pem")
os.environ["AGNES_PUBLIC_KEY"] = os.path.join(_scratch, "no-key", "public.pem")
os.environ["AGNES_APPROVED_DIR"] = os.path.join(_scratch, "approved")

# M11: verify-external and compare-models save results for the board; tests write elsewhere.
os.environ["AGNES_RESULTS_DIR"] = os.path.join(_scratch, "results")
