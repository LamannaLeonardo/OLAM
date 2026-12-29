import subprocess
import sys

SCRIPT = """
from unified_planning.shortcuts import get_environment

environment = get_environment()
from olam.OLAM import OLAM

assert get_environment() is environment
"""


def test_import_keeps_global_environment():
    # Run in a new process, since olam may be already imported by other tests
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
