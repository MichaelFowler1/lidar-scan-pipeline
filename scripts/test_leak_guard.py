# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""test_leak_guard.py — prove the publish-time path-leak guard actually fires.

A guard that has only ever returned "clean" is indistinguishable from a guard
that never fires. This plants each kind of local path into a throwaway bundle
and checks it is caught, then checks a clean bundle passes.

    python scripts/test_leak_guard.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from package_dataset import find_path_leaks

CASES = {
    "wsl home": "/home/alice/lidar-scan-pipeline/processed/object02",
    "windows drive via wsl": "/mnt/c/Users/Alice/Downloads/25203c8932",
    "windows native": "C:\\Users\\Alice\\Downloads",
    "macos home": "/Users/alice/captures/abc123",
    "wsl unc path": "\\\\wsl.localhost\\Ubuntu\\home\\alice\\lidar-scan-pipeline",
}


def main() -> int:
    failures = 0

    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        # a clean bundle must pass
        (out / "provenance.json").write_text(json.dumps(
            {"capture_id": "25203c8932", "n_frames": 253}))
        (out / "README.md").write_text("# obj\n\nNothing local here.\n")
        clean = find_path_leaks(out)
        if clean:
            print(f"FAIL clean bundle flagged: {clean}")
            failures += 1
        else:
            print("ok   clean bundle passes")

        # each planted path must be caught, in json and in markdown
        for name, leaked in CASES.items():
            for fname, payload in (
                ("provenance.json", json.dumps({"source_raw_dir": leaked})),
                ("README.md", f"Captured from {leaked} on a Tuesday.\n"),
            ):
                (out / fname).write_text(payload)
                found = find_path_leaks(out)
                if found:
                    print(f"ok   caught {name:22s} in {fname}")
                else:
                    print(f"FAIL missed {name:22s} in {fname}  ({leaked})")
                    failures += 1
                # reset to clean for the next case
                (out / "provenance.json").write_text(json.dumps({"capture_id": "x"}))
                (out / "README.md").write_text("# obj\n")

    print("\n" + ("all leak-guard cases pass" if not failures
                  else f"{failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
