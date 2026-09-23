# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
resolve_pose_convention.py — Decide, from real data, how Stray's odometry pose
must be interpreted.

Four candidate readings of the 4x4 built from odometry.csv (call it T):

    flip        T @ S          camera-to-world, ARKit axes  (our assumption)
    noflip      T              camera-to-world, already OpenCV-like
    inv_flip    inv(T) @ S     world-to-camera, ARKit axes
    inv_noflip  inv(T)         world-to-camera, already OpenCV-like

    where S = diag(1,-1,-1,1) flips the camera's local Y and Z.

Two independent scores, both computed by unprojecting real depth maps to world:

1. CROSS-VIEW CONSISTENCY (decisive). Take pairs of frames a short baseline
   apart. They see the same surfaces, so under the CORRECT convention their
   point clouds land on top of each other. We report the median nearest-
   neighbour distance between each pair. Correct => millimetres. Wrong => the
   clouds diverge.

2. OBJECT-AT-CENTRE. The phone orbited the object, so the object must sit near
   the centroid of the camera positions. We report the fraction of points within
   15 cm of that centroid. Correct => a dense cluster there. Wrong (e.g. depth
   projected backwards) => a hollow shell with a hole in the middle.

Usage:  python scripts/resolve_pose_convention.py --name <object>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

import stray_format as sf

S = sf.ARKIT_TO_OPENCV_CAMERA


def candidates(T: np.ndarray) -> dict[str, np.ndarray]:
    Ti = np.linalg.inv(T)
    return {
        "flip": T @ S,
        "noflip": T.copy(),
        "inv_flip": Ti @ S,
        "inv_noflip": Ti,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--raw", required=True, help="the ORIGINAL Stray folder")
    ap.add_argument("--n-frames", type=int, default=10)
    ap.add_argument("--baseline", type=int, default=8,
                    help="frame gap between the members of a comparison pair")
    ap.add_argument("--max-depth", type=float, default=0.6)
    args = ap.parse_args()

    raw = Path(args.raw)
    odo = sf.read_odometry_csv(raw / "odometry.csv")
    depth_files = sorted((raw / "depth").glob("*.png"))
    conf_files = sorted((raw / "confidence").glob("*.png"))
    n = min(len(odo), len(depth_files))

    d0 = np.array(Image.open(depth_files[0]))
    dh, dw = d0.shape[:2]
    # RGB-resolution intrinsics -> depth resolution
    rgb_w, rgb_h = 1920, 1440
    if odo.per_frame_K is None:
        raise SystemExit("this capture has no per-frame intrinsics")

    def depth_K(i):
        fx, fy, cx, cy = odo.per_frame_K[i]
        K = sf.Intrinsics(float(fx), float(fy), float(cx), float(cy), rgb_w, rgb_h)
        return sf.rgb_K_to_depth_K(K, dw, dh)

    # frames spread across the whole orbit, each paired with one `baseline` later
    starts = np.linspace(0, n - args.baseline - 1, args.n_frames).astype(int)

    def cloud(i, T_c2w):
        d = np.array(Image.open(depth_files[i])).astype(np.float32) / 1000.0
        c = np.array(Image.open(conf_files[i]))
        m = (d > 0) & (d < args.max_depth) & (c >= 2)
        ys, xs = np.nonzero(m)
        if len(ys) > 6000:
            sel = np.random.default_rng(0).choice(len(ys), 6000, replace=False)
            ys, xs = ys[sel], xs[sel]
        z = d[ys, xs]
        K = depth_K(i)
        P = np.stack([(xs - K.cx) * z / K.fx, (ys - K.cy) * z / K.fy, z], 1)
        return (T_c2w[:3, :3] @ P.T).T + T_c2w[:3, 3]

    cam_centre = np.array([odo.poses_arkit_c2w[i][:3, 3] for i in range(n)]).mean(0)

    print(f"capture      : {raw}")
    print(f"frames used  : {len(starts)} pairs, baseline {args.baseline}, "
          f"depth < {args.max_depth} m, high-confidence only")
    print(f"orbit centroid: {np.round(cam_centre, 3).tolist()}\n")
    print(f"{'hypothesis':12s} {'pair NN dist':>14s}  {'near centre':>12s}  {'bbox (m)':>22s}")
    print("-" * 68)

    results = {}
    for name in ["flip", "noflip", "inv_flip", "inv_noflip"]:
        dists, allpts = [], []
        for s in starts:
            Ta = candidates(odo.poses_arkit_c2w[s])[name]
            Tb = candidates(odo.poses_arkit_c2w[s + args.baseline])[name]
            A, B = cloud(s, Ta), cloud(s + args.baseline, Tb)
            if len(A) < 100 or len(B) < 100:
                continue
            pa = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A))
            pb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(B))
            dists.append(np.median(np.asarray(pa.compute_point_cloud_distance(pb))))
            allpts.append(A)
        X = np.concatenate(allpts, 0)
        near = float((np.linalg.norm(X - cam_centre, axis=1) < 0.15).mean())
        bbox = X.max(0) - X.min(0)
        med = float(np.median(dists))
        results[name] = (med, near)
        print(f"{name:12s} {med*1000:11.1f} mm  {near*100:11.1f}%  "
              f"{np.round(bbox,2).tolist()}")

    best = min(results, key=lambda k: results[k][0])
    print("-" * 68)
    print(f"\nBEST by cross-view consistency: '{best}' "
          f"({results[best][0]*1000:.1f} mm median agreement, "
          f"{results[best][1]*100:.1f}% of points within 15 cm of the orbit centre)")
    mapping = {
        "flip": "T_c2w_opencv = T_arkit @ diag(1,-1,-1,1)   [current code]",
        "noflip": "T_c2w_opencv = T_arkit                      (NO axis flip)",
        "inv_flip": "T_c2w_opencv = inv(T_arkit) @ diag(1,-1,-1,1)  (pose is world-to-camera)",
        "inv_noflip": "T_c2w_opencv = inv(T_arkit)                 (world-to-camera, no flip)",
    }
    print(f"  => {mapping[best]}")


if __name__ == "__main__":
    main()
