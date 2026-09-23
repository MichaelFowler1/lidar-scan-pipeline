# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
verify_fusion.py — Eyeball capture quality before scaling up.

Given ONE object's normalized frames (output of stray_convert.py), run
RGB-D / TSDF fusion with Open3D to produce a point cloud + mesh, and save a
quick offscreen render so you can judge the scan without a GUI.

    processed/<name>/  --->  processed/<name>/fusion/pointcloud.ply
                             processed/<name>/fusion/mesh.ply
                             renders/<name>_preview.png

If a ground-truth mesh exists (samples/<name>_ground_truth.ply, written by the
synthetic generator), it also reports mean reconstruction error — a sanity
check that the WHOLE chain (pose convention, intrinsics, depth units) is right.
On a REAL capture there is no ground truth; you judge quality from the render.

Confidence handling: depth pixels below --min-confidence are dropped (set to 0,
which Open3D ignores). ARKit confidence {0,1,2} = low/medium/high.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image

import stray_format as sf


def _to_o3d_intrinsic(d: dict) -> o3d.camera.PinholeCameraIntrinsic:
    return o3d.camera.PinholeCameraIntrinsic(
        width=d["width"], height=d["height"],
        fx=d["fx"], fy=d["fy"], cx=d["cx"], cy=d["cy"])


def fuse(proc_dir: Path, voxel: float, sdf_trunc: float, depth_trunc: float,
         min_conf: int):
    cams = json.loads((proc_dir / "cameras.json").read_text())
    traj = json.loads((proc_dir / "trajectory.json").read_text())["frames"]
    # Per-frame intrinsics (autofocus drifts them across a real capture); fall
    # back to the nominal static ones if a frame lacks them.
    nominal_depth = cams.get("nominal_depth_intrinsics") or cams["depth_intrinsics"]
    dw, dh = nominal_depth["width"], nominal_depth["height"]
    depth_scale = cams["depth_scale_mm_per_unit"]

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    n_used = 0
    for idx, fr in enumerate(traj):
        # frame files are stored by sequential index matching trajectory order
        stem = sf.frame_stem(idx)

        color = Image.open(proc_dir / "color" / f"{stem}.png").convert("RGB")
        if color.size != (dw, dh):
            # color is full RGB-res; resample to depth res (shared optical axis)
            color = color.resize((dw, dh), Image.BILINEAR)
        color_np = np.asarray(color, dtype=np.uint8)

        depth_np = np.array(Image.open(proc_dir / "depth" / f"{stem}.png")).astype(np.uint16)

        conf_path = proc_dir / "confidence" / f"{stem}.png"
        if conf_path.exists() and min_conf > 0:
            conf = np.array(Image.open(conf_path))
            depth_np = np.where(conf >= min_conf, depth_np, 0).astype(np.uint16)

        color_o3d = o3d.geometry.Image(np.ascontiguousarray(color_np))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(depth_np))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, depth_o3d, depth_scale=depth_scale,
            depth_trunc=depth_trunc, convert_rgb_to_intensity=False)

        intr = _to_o3d_intrinsic(fr.get("depth_intrinsics") or nominal_depth)
        extrinsic = np.array(fr["world_to_camera"], dtype=np.float64)
        volume.integrate(rgbd, intr, extrinsic)
        n_used += 1

    pcd = volume.extract_point_cloud()
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return pcd, mesh, n_used


def offscreen_render(mesh: o3d.geometry.TriangleMesh, out_png: Path,
                     size=(1024, 768)) -> None:
    r = o3d.visualization.rendering.OffscreenRenderer(*size)
    r.scene.set_background([0.1, 0.1, 0.12, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultLit"
    r.scene.add_geometry("mesh", mesh, mat)
    bounds = mesh.get_axis_aligned_bounding_box()
    center = bounds.get_center()
    extent = np.linalg.norm(bounds.get_extent())
    eye = center + np.array([extent, extent * 0.8, extent])
    r.scene.camera.look_at(center, eye, [0, 1, 0])
    r.scene.scene.set_sun_light([-0.5, -1, -0.5], [1, 1, 1], 90000)
    img = r.render_to_image()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_image(str(out_png), img)


def compare_to_gt(mesh: o3d.geometry.TriangleMesh, gt_path: Path) -> dict | None:
    if not gt_path.exists():
        return None
    gt = o3d.io.read_triangle_mesh(str(gt_path))
    if gt.is_empty() or mesh.is_empty():
        return None
    rec_pts = mesh.sample_points_uniformly(20000)
    gt_pts = gt.sample_points_uniformly(20000)
    d_rec_to_gt = np.asarray(rec_pts.compute_point_cloud_distance(gt_pts))
    d_gt_to_rec = np.asarray(gt_pts.compute_point_cloud_distance(rec_pts))
    return {
        "mean_recon_to_gt_mm": float(d_rec_to_gt.mean() * 1000),
        "mean_gt_to_recon_mm": float(d_gt_to_rec.mean() * 1000),
        "chamfer_mm": float((d_rec_to_gt.mean() + d_gt_to_rec.mean()) / 2 * 1000),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--name", required=True)
    ap.add_argument("--processed", default=None)
    ap.add_argument("--voxel", type=float, default=0.004, help="TSDF voxel size (m)")
    ap.add_argument("--sdf-trunc", type=float, default=0.02)
    ap.add_argument("--depth-trunc", type=float, default=3.0, help="max depth (m)")
    ap.add_argument("--min-confidence", type=int, default=1,
                    help="drop depth below this ARKit confidence (0/1/2)")
    args = ap.parse_args()

    proc = Path(args.processed) if args.processed else root / "processed" / args.name
    pcd, mesh, n_used = fuse(proc, args.voxel, args.sdf_trunc,
                             args.depth_trunc, args.min_confidence)

    fusion_dir = proc / "fusion"
    fusion_dir.mkdir(exist_ok=True)
    o3d.io.write_point_cloud(str(fusion_dir / "pointcloud.ply"), pcd)
    o3d.io.write_triangle_mesh(str(fusion_dir / "mesh.ply"), mesh)

    render_png = root / "renders" / f"{args.name}_preview.png"
    offscreen_render(mesh, render_png)

    print(f"[ok] fused {n_used} frames")
    print(f"     points   : {len(pcd.points):,}")
    print(f"     mesh      : {len(mesh.vertices):,} verts / {len(mesh.triangles):,} tris")
    bb = mesh.get_axis_aligned_bounding_box()
    print(f"     bbox (m)  : {np.round(bb.get_extent(), 3).tolist()}")
    print(f"     pointcloud: {fusion_dir / 'pointcloud.ply'}")
    print(f"     mesh      : {fusion_dir / 'mesh.ply'}")
    print(f"     render    : {render_png}")

    gt = compare_to_gt(mesh, root / "samples" / f"{args.name}_ground_truth.ply")
    if gt:
        print(f"     [synthetic GT] chamfer={gt['chamfer_mm']:.2f} mm "
              f"(recon->gt={gt['mean_recon_to_gt_mm']:.2f}, "
              f"gt->recon={gt['mean_gt_to_recon_mm']:.2f})")
        print("     A few mm = pose/intrinsic/depth handling is CORRECT end-to-end.")


if __name__ == "__main__":
    main()
