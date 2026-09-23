# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
export_nerfstudio.py — Write a Nerfstudio transforms.json from our normalized
format, ready for `ns-train splatfacto`.

[STRUCTURE VERIFIED on synthetic data; NERFSTUDIO CONSUMPTION UNVERIFIED — you
have not installed/run nerfstudio yet. Re-verify by actually loading the output
once nerfstudio is set up: see docs/NERFSTUDIO_SPLATFACTO.md]

Convention note: our poses are OpenCV camera-to-world (+Z forward, +Y down).
Nerfstudio's transforms.json expects OpenGL/Blender camera axes
(+X right, +Y up, +Z back), so we flip the camera's local Y and Z again — the
same axis-flip S = diag(1,-1,-1,1) used elsewhere (it is its own inverse).
Images referenced are the full-resolution color frames, so we use RGB intrinsics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import stray_format as sf


def build_transforms(proc_dir: Path) -> dict:
    cams = json.loads((proc_dir / "cameras.json").read_text())
    traj = json.loads((proc_dir / "trajectory.json").read_text())["frames"]
    K = cams["rgb_intrinsics"]

    S = sf.ARKIT_TO_OPENCV_CAMERA  # diag(1,-1,-1,1): OpenCV<->OpenGL camera flip
    frames = []
    for i, fr in enumerate(traj):
        c2w_opencv = np.array(fr["camera_to_world"], dtype=np.float64)
        c2w_opengl = c2w_opencv @ S
        frames.append({
            "file_path": f"color/{sf.frame_stem(i)}.png",
            "transform_matrix": c2w_opengl.tolist(),
        })

    return {
        "camera_model": "OPENCV",
        "fl_x": K["fx"], "fl_y": K["fy"], "cx": K["cx"], "cy": K["cy"],
        "w": K["width"], "h": K["height"],
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--processed", default=None)
    args = ap.parse_args()
    proc = Path(args.processed) if args.processed else root / "processed" / args.name

    t = build_transforms(proc)
    out = proc / "transforms.json"
    out.write_text(json.dumps(t, indent=2))
    print(f"[ok] wrote {out}  ({len(t['frames'])} frames, {t['w']}x{t['h']})")
    print("     next: see docs/NERFSTUDIO_SPLATFACTO.md (do NOT run yet)")


if __name__ == "__main__":
    main()
