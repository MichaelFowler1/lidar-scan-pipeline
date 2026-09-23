#!/usr/bin/env bash
# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

# End-to-end smoke test on synthetic data. No iPhone capture required.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "==> [1/4] stray_format self-test"
$PY scripts/stray_format.py

echo "==> [2/4] generate synthetic Stray capture"
$PY scripts/make_synthetic_capture.py --name synthetic_cube

echo "==> [3/4] convert raw -> normalized"
$PY scripts/stray_convert.py --name synthetic_cube

echo "==> [4/4] TSDF fusion + preview render + GT check"
$PY scripts/verify_fusion.py --name synthetic_cube

echo "==> done. See renders/synthetic_cube_preview.png"
