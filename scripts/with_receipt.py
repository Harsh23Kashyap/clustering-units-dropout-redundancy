"""Run one expensive command from the package root and keep a gzip receipt of it (prt.integrity.run_with_receipt).

Usage: python scripts/with_receipt.py <receipt.json.gz> <timeout_seconds> -- <command with paths relative to the package root>
"""
import os
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PKG, "..", "..", "toolkit"))
from prt import integrity  # noqa: E402

if __name__ == "__main__":
    receipt, timeout, sep, *cmd = sys.argv[1:]
    assert sep == "--" and cmd, __doc__
    receipt = os.path.abspath(receipt)
    # The child runs from the package root; the receipt then records relative paths only, no local home folder.
    os.chdir(PKG)
    rec = integrity.run_with_receipt(cmd, receipt, timeout=int(timeout))
    sys.stdout.write(rec["stdout"][-4000:])
    sys.stderr.write(rec["stderr"][-2000:])
    sys.exit(0 if rec["returncode"] == 0 else 1)
