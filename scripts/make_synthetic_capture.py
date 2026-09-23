# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
make_synthetic_capture.py — Generate a FAKE Stray Scanner export for testing.

You do not yet have a real Stray capture on disk. This script renders a known
object (a vertex-colored cuboid with an off-center marker sphere, so its
orientation is unambiguous) from a ring of virtual cameras and writes the
result in exactly the on-disk layout Stray Scanner produces:

    raw/<name>/
        camera_matrix.csv   (RGB-resolution K)
        odometry.csv        (ARKit camera-to-world poses)
        imu.csv             (synthetic gravity + zero rotation-rate)
        rgb.mp4             (H.264 color video)
        depth/000000.png…   (uint16 millimetre depth, LiDAR resolution)
        confidence/000000.png…  (all "high")

It also drops a ground-truth mesh at samples/<name>_ground_truth.ply so you can
compare the fused reconstruction against what was actually rendered.

KEY POINT ABOUT THE POSE TEST
-----------------------------
Open3D renders with OpenCV-convention extrinsics. We build the ring cameras in
OpenCV convention, render with them, then convert each pose to ARKit convention
via stray_format.opencv_c2w_to_arkit_c2w() before writing odometry.csv. The
converter (stray_convert.py) does the *inverse* conversion. So a correct
end-to-end reconstruction proves the ARKit<->OpenCV handling is right — this is
the single most error-prone part of ingesting Stray data.

NOTE: This is SYNTHETIC. Depth is perfect and noise-free; a real LiDAR capture
has quantization, dropouts, and low-confidence edges. Use this only to validate
the *plumbing*, not capture quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import cv2
import imageio.v2 as imageio
import open3d as o3d

import stray_format as sf


def build_scene() -> tuple[o3d.geometry.TriangleMesh, o3d.geometry.TriangleMesh]:
    """A recognizable, asymmetric, vertex-colored object centered near origin."""
    box = o3d.geometry.TriangleMesh.create_box(width=0.20, height=0.24, depth=0.16)
    box.translate(-box.get_center())  # center at origin
    v = np.asarray(box.vertices)
    # Position-based color gradient so every face carries texture signal.
    c = (v - v.min(0)) / (v.max(0) - v.min(0) + 1e-9)
    box.vertex_colors = o3d.utility.Vector3dVector(c)
    box.compute_vertex_normals()

    # Small marker sphere stuck to one top corner => orientation is unambiguous.
    marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.035)
    marker.translate([0.10, 0.12, 0.08])
    marker.paint_uniform_color([1.0, 0.1, 0.1])
    marker.compute_vertex_normals()

    combined = box + marker
    return combined, combined


def look_at_opencv_c2w(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Build an OpenCV-convention camera-to-world matrix (camera looks +Z)."""
    forward = target - eye
    forward /= np.linalg.norm(forward)          # +Z (into scene)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)              # +X
    down = np.cross(forward, right)             # +Y (OpenCV: Y points down)
    R = np.stack([right, down, forward], axis=1)  # columns = camera axes in world
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = eye
    return T


def ring_poses(n: int, radius: float, elevation_deg: float,
               center: np.ndarray) -> list[np.ndarray]:
    """n OpenCV camera-to-world poses on a ring looking at `center`."""
    poses = []
    el = np.radians(elevation_deg)
    for i in range(n):
        az = 2 * np.pi * i / n
        eye = center + np.array([
            radius * np.cos(el) * np.cos(az),
            radius * np.sin(el),                # world +Y is up
            radius * np.cos(el) * np.sin(az),
        ])
        poses.append(look_at_opencv_c2w(eye, center.copy(), up=np.array([0.0, 1.0, 0.0])))
    return poses


def render_view(renderer: o3d.visualization.rendering.OffscreenRenderer,
                K: sf.Intrinsics, T_c2w_opencv: np.ndarray):
    """Render one color + depth image with the given OpenCV pose."""
    extrinsic = sf.opencv_c2w_to_extrinsic(T_c2w_opencv)
    renderer.setup_camera(K.as_matrix(), extrinsic, K.width, K.height)
    color = np.asarray(renderer.render_to_image())
    depth = np.asarray(renderer.render_to_depth_image(z_in_view_space=True))
    return color, depth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="synthetic_cube")
    ap.add_argument("--out-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--radius", type=float, default=0.6)
    ap.add_argument("--elevation", type=float, default=20.0)
    ap.add_argument("--rgb-size", type=int, nargs=2, default=[512, 384],
                    help="RGB frame WIDTH HEIGHT (higher than depth, like real Stray)")
    ap.add_argument("--depth-size", type=int, nargs=2, default=list(sf.DEFAULT_DEPTH_SIZE),
                    help="Depth map WIDTH HEIGHT (LiDAR resolution)")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    rec = out_root / "raw" / args.name
    (rec / "depth").mkdir(parents=True, exist_ok=True)
    (rec / "confidence").mkdir(parents=True, exist_ok=True)
    (out_root / "samples").mkdir(parents=True, exist_ok=True)

    rgb_w, rgb_h = args.rgb_size
    depth_w, depth_h = args.depth_size

    # RGB-resolution intrinsics (~60° horizontal FOV), what camera_matrix.csv holds.
    fx = fy = 0.5 * rgb_w / np.tan(np.radians(60.0) / 2)
    rgb_K = sf.Intrinsics(fx=fx, fy=fy, cx=rgb_w / 2.0, cy=rgb_h / 2.0,
                          width=rgb_w, height=rgb_h)
    depth_K = sf.rgb_K_to_depth_K(rgb_K, depth_w, depth_h)

    scene, gt_mesh = build_scene()
    o3d.io.write_triangle_mesh(
        str(out_root / "samples" / f"{args.name}_ground_truth.ply"), gt_mesh)

    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"  # exact vertex colors, no lighting variation

    # ONE renderer only (at RGB resolution). Creating two OffscreenRenderer
    # instances in a single process intermittently crashes Filament/EGL under
    # WSL headless. We render color + depth at RGB res, then downsample depth to
    # the LiDAR resolution with nearest-neighbour (matches depth_K, which is
    # rgb_K rescaled by the same factor).
    renderer = o3d.visualization.rendering.OffscreenRenderer(rgb_w, rgb_h)
    renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])  # white bg => depth==0 there
    renderer.scene.add_geometry("obj", scene, mat)

    center = np.array([0.0, 0.0, 0.0])
    poses_opencv = ring_poses(args.frames, args.radius, args.elevation, center)

    sf.write_camera_matrix_csv(rec / "camera_matrix.csv", rgb_K)

    color_frames = []
    timestamps, frame_ids, poses_arkit = [], [], []
    for i, T_cv in enumerate(poses_opencv):
        color, depth_full = render_view(renderer, rgb_K, T_cv)

        color_frames.append(np.ascontiguousarray(color[:, :, :3], dtype=np.uint8))

        # Background (no hit) comes back as 0 or beyond far plane -> mark invalid.
        depth_full = np.nan_to_num(depth_full, nan=0.0, posinf=0.0, neginf=0.0)
        depth_full[depth_full > 5.0] = 0.0
        # Downsample RGB-res depth -> LiDAR-res with nearest (preserves metric mm).
        depth_m = cv2.resize(depth_full, (depth_w, depth_h), interpolation=cv2.INTER_NEAREST)
        depth_mm = np.clip(depth_m * sf.DEPTH_SCALE_MM_PER_UNIT, 0, 65535).astype(np.uint16)
        # imageio writes a true 16-bit PNG for uint16 (avoids Pillow mode= deprecation).
        imageio.imwrite(rec / "depth" / f"{sf.frame_stem(i)}.png", depth_mm)

        conf = np.where(depth_mm > 0, 2, 0).astype(np.uint8)  # high where we have depth
        imageio.imwrite(rec / "confidence" / f"{sf.frame_stem(i)}.png", conf)

        timestamps.append(round(i / args.fps, 6))
        frame_ids.append(i)
        poses_arkit.append(sf.opencv_c2w_to_arkit_c2w(T_cv))  # <-- store ARKit-style

    # Real odometry.csv is 15 columns and carries PER-FRAME intrinsics that
    # drift with autofocus (~2.5% over a real capture). Emit the same layout,
    # with a little jitter, so the converter's real parsing path is exercised.
    jitter = np.random.default_rng(1).normal(0.0, 0.004, size=len(poses_arkit))
    per_frame_K = np.stack([
        rgb_K.fx * (1 + jitter),
        rgb_K.fy * (1 + jitter),
        np.full(len(poses_arkit), rgb_K.cx),
        np.full(len(poses_arkit), rgb_K.cy),
    ], axis=1)
    sf.write_odometry_csv(rec / "odometry.csv", timestamps, frame_ids,
                          poses_arkit, per_frame_K=per_frame_K)

    # rgb.mp4 (H.264), matching Stray. macro_block_size=1 keeps our exact size.
    imageio.mimwrite(rec / "rgb.mp4", color_frames, fps=args.fps,
                     codec="libx264", quality=9, macro_block_size=1)

    # Synthetic imu.csv: gravity on -Y (device roughly upright), tiny noise.
    rng = np.random.default_rng(0)
    with open(rec / "imu.csv", "w") as f:
        f.write("timestamp,a_x,a_y,a_z,alpha_x,alpha_y,alpha_z\n")
        for k in range(args.frames * 5):  # IMU faster than camera
            ts = round(k / (args.fps * 5), 6)
            a = np.array([0, -9.81, 0]) + rng.normal(0, 0.02, 3)
            g = rng.normal(0, 0.005, 3)
            f.write(f"{ts},{a[0]:.5f},{a[1]:.5f},{a[2]:.5f},{g[0]:.5f},{g[1]:.5f},{g[2]:.5f}\n")

    print(f"[ok] synthetic Stray capture written to: {rec}")
    print(f"     frames={args.frames}  rgb={rgb_w}x{rgb_h}  depth={depth_w}x{depth_h}")
    print(f"     ground truth mesh: samples/{args.name}_ground_truth.ply")
    print("     NOTE: synthetic data — perfect depth, no LiDAR noise/dropouts.")


if __name__ == "__main__":
    main()
