"""Shared test setup.

No test talks to the real Agnes API, so the request throttle (--max-rpm) is switched off
for the suite: otherwise every fake reply after the first would wait 2 s. The throttle
itself is tested with its own settings in test_max_rpm.py.
"""

import os

os.environ["AGNES_MAX_RPM"] = "0"
