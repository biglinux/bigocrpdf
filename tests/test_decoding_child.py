"""The limits a fork of the decoding process sets on itself before it decodes.

Each runs in a child interpreter: a limit set here would hold the test run.
"""

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _child(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT / "src")},
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )


_ALLOCATE_PAST_LIMIT = """
from bigocrpdf.utils.decoding_child import limit_memory
limit_memory(32 << 20)
small = bytearray(16 << 20)
try:
    large = bytearray(512 << 20)
except MemoryError:
    print("refused")
else:
    print("allocated")
"""


def test_address_limit_refuses_past_budget() -> None:
    """Guards: security refusal: a decode past what the image declares fails in the fork."""
    child = _child(_ALLOCATE_PAST_LIMIT)

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "refused"
