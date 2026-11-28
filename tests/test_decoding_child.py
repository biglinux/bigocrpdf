"""The limits a fork of the decoding process sets on itself before it decodes.

Each runs in a child interpreter: a limit set here would hold the test run.
"""

import os
import signal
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


_SPIN_PAST_CPU_LIMIT = """
from bigocrpdf.utils import decoding_child
decoding_child.IMAGE_DECODE_TIMEOUT_SECS = 1
decoding_child._limit_cpu()
while True:
    pass
"""


def test_cpu_limit_ends_spinning_decode() -> None:
    """Guards: security refusal: a decoder stuck in a loop is stopped by the kernel."""
    child = _child(_SPIN_PAST_CPU_LIMIT)

    assert child.returncode == -signal.SIGXCPU


_STORED_JPEG_LIMIT = """
import io, resource
from PIL import Image
from bigocrpdf.utils.decoding_child import _decode_stored
buffer = io.BytesIO()
Image.new("RGB", (640, 480), "white").save(buffer, "JPEG")
with open("/proc/self/statm", encoding="ascii") as statm:
    size = int(statm.read().split()[0]) * resource.getpagesize()
_decode_stored("jpeg", buffer.getvalue(), 1_000_000, 1_000_000)
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
print(soft != resource.RLIM_INFINITY and soft - size < 256 << 20)
"""


def test_stored_jpeg_decoded_under_address_limit() -> None:
    """Guards: security refusal: a stored JPEG's decode is held near its pixels' size."""
    child = _child(_STORED_JPEG_LIMIT)

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "True"
