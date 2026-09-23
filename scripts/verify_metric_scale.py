# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
verify_metric_scale.py — Confirm the depth scale WITHOUT a tape measure.

ARKit's camera trajectory is metrically anchored: visual-inertial odometry fuses
the accelerometer, which is referenced to gravity, so the translation between
frames is in true metres. Depth, by contrast, is whatever our unit assumption
says it is (we assume the uint16 PNG holds millimetres).

Those two must agree. Unproject the same surface from two viewpoints that are a
real distance apart: if the depth scale is right, the two point clouds land on
top of each other. If depth were, say, 30 % too small, each view would place the
surface at the wrong distance and the clouds would separate — by an amount
proportional to the camera baseline.

So we sweep a multiplier on depth and measure cross-view agreement at each. The
minimum lands at the TRUE scale. If the minimum is at 1.0, the millimetre
assumption is correct and the reconstruction is metrically sound.

    python scripts/verify_metric_scale.py --raw /path/to/<recording>

This is a genuine independent check: the poses supply the metre reference, the
depth supplies the geometry, and nothing about the object needs to be known.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

import stray_format as sf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--n-pairs", type=int, default=14)
    ap.add_argument("--baseline", type=int, default=40,
                    help="frame gap in a pair; larger = more sensitive to scale")
    ap.add_argument("--max-depth", type=float, default=1.0)
    ap.add_argument("--scales", type=float, nargs="*",
                    default=[0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4])
    args = ap.parse_args()

    raw = Path(args.raw)
    odo = sf.read_odometry_csv(raw / "odometry.csv")
    depth_files = sorted((raw / "depth").glob("*.png"))
    conf_files = sorted((raw / "confidence").glob("*.png"))
    n = min(len(odo), len(depth_files), len(conf_files))
    d0 = np.array(Image.open(depth_files[0]))
    dh, dw = d0.shape[:2]
    rgb_w, rgb_h = 1920, 1440

    def depth_K(i):
        fx, fy, cx, cy = odo.per_frame_K[i]
        return sf.rgb_K_to_depth_K(
            sf.Intrinsics(float(fx), float(fy), float(cx), float(cy), rgb_w, rgb_h),
            dw, dh)

    starts = np.linspace(0, n - args.baseline - 1, args.n_pairs).astype(int)

    # how far the camera actually moved between the paired frames
    baselines = [np.linalg.norm(odo.poses_arkit_c2w[s + args.baseline][:3, 3]
                                - odo.poses_arkit_c2w[s][:3, 3]) for s in starts]

    def cloud(i, scale):
        d = np.array(Image.open(depth_files[i])).astype(np.float32) / 1000.0 * scale
        c = np.array(Image.open(conf_files[i]))
        m = (d > 0) & (d < args.max_depth * scale) & (c >= 2)
        ys, xs = np.nonzero(m)
        if len(ys) > 5000:
            sel = np.random.default_rng(0).choice(len(ys), 5000, replace=False)
            ys, xs = ys[sel], xs[sel]
        z = d[ys, xs]
        K = depth_K(i)
        P = np.stack([(xs - K.cx) * z / K.fx, (ys - K.cy) * z / K.fy, z], 1)
        T = sf.arkit_c2w_to_opencv_c2w(odo.poses_arkit_c2w[i])  # metric poses, fixed
        return (T[:3, :3] @ P.T).T + T[:3, 3]

    print(f"capture        : {raw}")
    print(f"pairs          : {len(starts)}, baseline {args.baseline} frames")
    print(f"camera moved   : {np.mean(baselines)*100:.1f} cm between paired frames "
          f"(min {np.min(baselines)*100:.1f}, max {np.max(baselines)*100:.1f})")
    print("\nPoses stay fixed at ARKit's true metres; only the DEPTH is rescaled.")
    print(f"\n{'depth scale':>12s}  {'cross-view disagreement':>24s}")
    print("-" * 40)

    results = {}
    for s in args.scales:
        ds = []
        for st in starts:
            A, B = cloud(int(st), s), cloud(int(st + args.baseline), s)
            if len(A) < 200 or len(B) < 200:
                continue
            pa = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A))
            pb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(B))
            ds.append(np.median(np.asarray(pa.compute_point_cloud_distance(pb))))
        med = float(np.median(ds))
        results[s] = med
        bar = "#" * int(med * 1000 / 1.5)
        mark = "  <-- assumed (millimetres)" if abs(s - 1.0) < 1e-9 else ""
        print(f"{s:12.2f}  {med*1000:20.1f} mm  {bar}{mark}")

    best = min(results, key=results.get)
    print("-" * 40)
    print(f"\nBest agreement at depth scale = {best:.2f} "
          f"({results[best]*1000:.1f} mm)")
    if abs(best - 1.0) < 1e-9:
        print("=> The millimetre assumption is CORRECT. Depth is consistent with")
        print("   ARKit's metric trajectory, so reconstructed sizes are true metres.")
    else:
        print(f"=> Depth appears to be off by {(best-1)*100:+.0f} %. Sizes measured")
        print(f"   from the mesh should be multiplied by {best:.3f}.")


if __name__ == "__main__":
    main()
