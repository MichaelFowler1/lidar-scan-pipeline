# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
crop_object.py — Isolate the scanned object from a fused scene and render it.

TSDF fusion of an orbit capture reconstructs everything inside the camera
frusta: the object, the table it sits on, and whatever was behind it. For an
object dataset we want just the object.

We locate it geometrically: every camera was pointed at the object, so the
object sits where the cameras' optical axes converge. We solve for the point
minimizing squared distance to all view rays (a small least-squares problem),
crop a box around it, keep the largest connected cluster, and render turntable
views.

    python scripts/crop_object.py --name <object> --radius 0.12

Also reports the cropped object's dimensions, which is what you compare against
a ruler measurement of the real thing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def ray_convergence_point(centers: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Least-squares intersection of rays (p_i, d_i).

    Minimizes sum_i || (I - d_i d_i^T)(x - p_i) ||^2 -> linear system A x = b.
    """
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in zip(centers, dirs):
        d = d / np.linalg.norm(d)
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ p
    return np.linalg.solve(A, b)


def object_center(proc: Path) -> tuple[np.ndarray, np.ndarray]:
    traj = json.loads((proc / "trajectory.json").read_text())["frames"]
    centers, dirs = [], []
    for fr in traj:
        T = np.array(fr["camera_to_world"], dtype=np.float64)
        centers.append(T[:3, 3])
        dirs.append(T[:3, 2])       # OpenCV convention: +Z is the viewing axis
    centers = np.array(centers)
    return ray_convergence_point(centers, np.array(dirs)), centers


def render_views(geom, out_png: Path, n_views: int = 4, size=(512, 512)) -> None:
    """Render n_views around the object and tile them into one image."""
    imgs = []
    bounds = geom.get_axis_aligned_bounding_box()
    c = bounds.get_center()
    ext = float(np.linalg.norm(bounds.get_extent())) or 0.2
    r = o3d.visualization.rendering.OffscreenRenderer(*size)
    r.scene.set_background([0.05, 0.05, 0.07, 1.0])
    mat = o3d.visualization.rendering.MaterialRecord()
    is_cloud = isinstance(geom, o3d.geometry.PointCloud)
    mat.shader = "defaultUnlit" if is_cloud else "defaultLit"
    if is_cloud:
        mat.point_size = 3.0
    r.scene.add_geometry("g", geom, mat)
    # Disable tone mapping / bloom. Filament's post-processing brightens the
    # image enough to turn a black object cream, which is actively misleading
    # in a preview that ships inside the published bundle. With it off, an
    # unlit point cloud renders its true per-point colour.
    try:
        r.scene.view.set_post_processing(False)
    except Exception:
        pass
    r.scene.scene.set_sun_light([-0.5, -1, -0.5], [1, 1, 1], 45000)
    for k in range(n_views):
        a = 2 * np.pi * k / n_views
        eye = c + np.array([ext * np.cos(a), ext * 0.45, ext * np.sin(a)])
        r.scene.camera.look_at(c, eye, [0, 1, 0])
        imgs.append(np.asarray(r.render_to_image()))
    top = np.concatenate(imgs[:2], axis=1)
    bot = np.concatenate(imgs[2:4], axis=1) if len(imgs) >= 4 else top
    o3d.io.write_image(str(out_png),
                       o3d.geometry.Image(np.concatenate([top, bot], axis=0)))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--radius", type=float, default=0.12,
                    help="half-size of the crop box around the object (m)")
    ap.add_argument("--cluster-eps", type=float, default=0.01,
                    help="DBSCAN neighbourhood for isolating the object (m)")
    ap.add_argument("--min-points", type=int, default=200)
    ap.add_argument("--min-cluster-frac", type=float, default=0.25,
                    help="a cluster must hold at least this fraction of the "
                         "largest cluster's points to be considered the object")
    ap.add_argument("--keep-plane", action="store_true",
                    help="do NOT strip the supporting surface")
    ap.add_argument("--plane-thresh", type=float, default=0.006,
                    help="RANSAC inlier distance for the support plane (m)")
    ap.add_argument("--plane-passes", type=int, default=2)
    ap.add_argument("--plane-fit-inner", type=float, default=0.62,
                    help="fit the support plane only from points beyond this "
                         "fraction of the crop radius, so the object's own faces "
                         "are never candidates (matters for boxy objects)")
    args = ap.parse_args()

    proc = root / "processed" / args.name
    center, cam_centers = object_center(proc)
    print(f"[info] camera orbit centroid : {np.round(cam_centers.mean(0), 3).tolist()}")
    print(f"[info] view-ray convergence  : {np.round(center, 3).tolist()}  <- object")

    pcd = o3d.io.read_point_cloud(str(proc / "fusion" / "pointcloud.ply"))
    print(f"[info] full scene points     : {len(pcd.points):,}")

    half = args.radius
    # Crop a HORIZONTAL cylinder around the object's (X,Z), spanning all heights,
    # rather than a symmetric box. Ray-convergence pins the horizontal position
    # reliably but its vertical estimate can be metres off on some captures (on a
    # short mug it landed 14 cm below the object, so a symmetric box fell through
    # the floor and captured nothing). The object rests somewhere along this
    # column; plane removal below discards the floor and clustering finds it.
    all_pts = np.asarray(pcd.points)
    horiz = np.linalg.norm(all_pts[:, [0, 2]] - center[[0, 2]], axis=1)
    keep = np.where(horiz <= half)[0]
    obj = pcd.select_by_index(keep)
    print(f"[info] after {2*half:.2f} m column crop: {len(obj.points):,}")
    if len(obj.points) == 0:
        raise SystemExit("nothing inside the crop column — widen --radius")

    # Remove the support surface (table). Without this the dominant cluster is
    # the tabletop, which the object is physically connected to, and any size
    # measurement describes the table rather than the object.
    # Fit the support plane using ONLY points well away from the object, then
    # delete that plane everywhere. Fitting on the whole crop is wrong for any
    # boxy object: a box is made entirely of planes, so RANSAC happily fits one
    # of the box's own faces and deletes the thing we are trying to isolate.
    # The support surface, unlike the object, extends past the crop's edges, so
    # an outer annulus samples it and nothing else.
    if not args.keep_plane:
        pts_all = np.asarray(obj.points)
        # Horizontal distance only — the vertical component of `center` is not
        # trustworthy (see the column-crop note above).
        r = np.linalg.norm(pts_all[:, [0, 2]] - center[[0, 2]], axis=1)
        r_inner = args.plane_fit_inner * half
        outer_idx = np.where(r >= r_inner)[0]
        if len(outer_idx) >= 200:
            # DETERMINISTIC support-plane fit. RANSAC (segment_plane) exposes no
            # seed in Open3D 0.19, and its run-to-run variation moved the final
            # measurement of a small dark object by 14 % — bimodally, between
            # 15.4 and 17.6 cm — which is wider than the +/-5 % acceptance gate
            # it feeds. A measurement that changes when you rerun the same
            # command is not a measurement.
            #
            # RANSAC is also unnecessary here: the world frame is gravity
            # aligned (+Y up), so the support surface is horizontal. We locate
            # its height as the densest band of outer-ring points along Y, then
            # least-squares fit a plane to that band, which allows for slight
            # tilt while staying fully reproducible.
            ring_pts = pts_all[outer_idx]
            y = ring_pts[:, 1]
            bins = np.arange(y.min(), y.max() + args.plane_thresh, args.plane_thresh)
            if len(bins) >= 2:
                hist, edges = np.histogram(y, bins=bins)
                y0 = edges[int(np.argmax(hist))] + args.plane_thresh / 2
                band = ring_pts[np.abs(y - y0) <= 2 * args.plane_thresh]
                if len(band) >= 50:
                    # least squares: y = ax + bz + c  ->  plane normal (a,-1,b)
                    A = np.c_[band[:, 0], band[:, 2], np.ones(len(band))]
                    coef, *_ = np.linalg.lstsq(A, band[:, 1], rcond=None)
                    nvec = np.array([coef[0], -1.0, coef[1]])
                    d = coef[2]
                    nn = np.linalg.norm(nvec)
                    dist = np.abs(pts_all @ nvec + d) / nn
                    obj = obj.select_by_index(np.where(dist > args.plane_thresh)[0])
                    tilt = np.degrees(np.arccos(min(1.0, abs(-1.0) / nn)))
                    print(f"[info] after plane removal   : {len(obj.points):,}  "
                          f"(support plane fitted deterministically beyond "
                          f"{r_inner*100:.0f} cm, tilt {tilt:.1f} deg)")
                else:
                    print("[warn] support band too sparse; skipping plane removal")
            else:
                print("[warn] support band undefined; skipping plane removal")
        else:
            print("[warn] too few points outside the object to fit a support "
                  "plane; skipping plane removal")

    # Pick the cluster sitting at the object's location. NOT the largest one:
    # leftover table edges and wall slivers are often bigger than the object.
    # The cameras all converged on the object, so proximity to that point is
    # the reliable selector.
    labels = np.array(obj.cluster_dbscan(eps=args.cluster_eps,
                                         min_points=10, print_progress=False))
    pts = np.asarray(obj.points)
    sizes = {lab: int((labels == lab).sum()) for lab in range(labels.max() + 1)}
    biggest = max(sizes.values()) if sizes else 0
    # A cluster must be SUBSTANTIAL before proximity is considered. Ranking on
    # proximity alone lets a tiny scrap that happens to sit nearer the centre
    # beat the object itself, which made the measurement swing wildly with the
    # crop radius (a 427-point fragment once won over a 15,000-point dumbbell).
    floor = max(args.min_points, args.min_cluster_frac * biggest)
    best, best_d = None, np.inf
    for lab, n in sizes.items():
        if n < floor:
            continue
        sel = np.where(labels == lab)[0]
        # Horizontal proximity to the orbit axis; vertical center is unreliable.
        d = np.linalg.norm(pts[sel].mean(0)[[0, 2]] - center[[0, 2]])
        if d < best_d:
            best, best_d = sel, d
    if best is not None:
        obj = obj.select_by_index(best)
        print(f"[info] cluster at object     : {len(obj.points):,} points, "
              f"centroid {best_d*100:.1f} cm from the orbit axis")
    else:
        print("[warn] no cluster passed --min-points; keeping the cropped cloud")

    # Axis-aligned extent is inflated whenever the object lies at an angle to
    # the world axes, so also report the ORIENTED extent (PCA of the points).
    # The oriented longest side is what you compare against a ruler.
    ext = obj.get_axis_aligned_bounding_box().get_extent()
    pts = np.asarray(obj.points)
    ctr = pts.mean(0)
    axes = np.linalg.svd(pts - ctr, full_matrices=False)[2]
    proj = (pts - ctr) @ axes.T
    oriented = proj.max(0) - proj.min(0)

    print(f"\n[MEASURED] axis-aligned box : "
          f"{ext[0]*100:.1f} x {ext[1]*100:.1f} x {ext[2]*100:.1f} cm")
    print(f"[MEASURED] oriented extent  : "
          f"{oriented[0]*100:.1f} x {oriented[1]*100:.1f} x {oriented[2]*100:.1f} cm")
    print(f"[MEASURED] longest dimension: {oriented[0]*100:.1f} cm"
          "   <-- compare this against a ruler")

    out_dir = proc / "fusion"
    o3d.io.write_point_cloud(str(out_dir / "object_cropped.ply"), obj)
    png = root / "renders" / f"{args.name}_object.png"
    render_views(obj, png)
    print(f"\n[ok] cropped cloud : {out_dir / 'object_cropped.ply'}")
    print(f"[ok] render        : {png}")


if __name__ == "__main__":
    main()
