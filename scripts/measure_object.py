# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
measure_object.py — Metric-scale gate: measure a rigid object's longest span.

A straight rigid object (a dumbbell bar, a ruler, a table leg) is the best
available check that the whole chain — depth units, per-frame intrinsics, pose
convention — reproduces real-world scale. Measure the same endpoint-to-endpoint
span in the mesh that you measure with a tape, and compare.

    python scripts/measure_object.py --name object02 --tape-cm 53.0

Two things corrupt a naive min/max measurement, so both are handled explicitly:

* FLOATING FRAGMENTS. TSDF leaves scraps at the edge of the capture volume. A
  single stray point beyond the real end inflates the span. We therefore report
  the raw span alongside spans after statistical-outlier removal and after
  robust percentile trimming, so you can see how much the answer depends on the
  cleaning rather than trusting one number.
* CROP CLIPPING. If the crop box is smaller than the object, the measurement is
  really measuring the box. We re-measure at several crop radii; if the span
  keeps growing with the radius, the object is being clipped.

Endpoints are rendered as markers so the measurement is auditable — check that
they sit on the ends of the bar and not on a scrap of rug.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def principal_span(pts: np.ndarray, lo_pct: float = 0.0, hi_pct: float = 100.0):
    """Span along the dominant axis, optionally trimming percentile tails."""
    ctr = pts.mean(0)
    axes = np.linalg.svd(pts - ctr, full_matrices=False)[2]
    proj = (pts - ctr) @ axes.T
    a = proj[:, 0]
    lo, hi = np.percentile(a, lo_pct), np.percentile(a, hi_pct)
    span = hi - lo
    # world-space endpoints at the trimmed extremes
    p_lo = ctr + axes[0] * lo
    p_hi = ctr + axes[0] * hi
    return span, p_lo, p_hi, axes


def load_object(proc: Path) -> o3d.geometry.PointCloud:
    p = proc / "fusion" / "object_cropped.ply"
    if not p.exists():
        raise SystemExit(f"missing {p} — run crop_object.py first")
    return o3d.io.read_point_cloud(str(p))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tape-cm", type=float, default=None,
                    help="the real measured length, for percent error")
    ap.add_argument("--pass-pct", type=float, default=5.0,
                    help="tolerance for the gate (percent)")
    ap.add_argument("--sor-neighbours", type=int, default=20)
    ap.add_argument("--sor-std", type=float, default=2.0)
    ap.add_argument("--axis-radius", type=float, default=None,
                    help="fixed radial cutoff from the fitted axis (m). Omit to "
                         "derive it from the object's own radial spread, which "
                         "works for both thin rods and wide cylinders.")
    ap.add_argument("--radial-pct", type=float, default=97.5,
                    help="percentile of radial distance used as the cutoff when "
                         "--axis-radius is not given")
    args = ap.parse_args()

    proc = root / "processed" / args.name
    pcd = load_object(proc)
    pts = np.asarray(pcd.points)
    print(f"object cloud: {len(pts):,} points\n")

    raw, _, _, _ = principal_span(pts)

    # statistical outlier removal: drops isolated floaters
    clean, keep = pcd.remove_statistical_outlier(nb_neighbors=args.sor_neighbours,
                                                 std_ratio=args.sor_std)
    cpts = np.asarray(clean.points)
    sor, p_lo, p_hi, axes = principal_span(cpts)
    p99, _, _, _ = principal_span(cpts, 0.5, 99.5)
    p98, _, _, _ = principal_span(cpts, 1.0, 99.0)

    print("longest-axis span:")
    print(f"  raw (all points)              : {raw*100:6.1f} cm")
    print(f"  after outlier removal         : {sor*100:6.1f} cm   "
          f"({len(pts)-len(cpts):,} points dropped)")
    print(f"  outlier-removed, 0.5-99.5 pct : {p99*100:6.1f} cm")
    print(f"  outlier-removed, 1-99 pct     : {p98*100:6.1f} cm")

    # AXIS-RESTRICTED estimate (the headline). Keeping only points close to the
    # fitted axis rejects support-surface and single-view smear that a plain
    # min/max picks up, and light percentile trimming stops one spike defining
    # an end. For an elongated rigid object this is far more stable than the
    # extremes: on the reference dumbbell it holds 53.1-53.5 cm across radial
    # cutoffs from 1.5 cm to 20 cm, while the raw extreme is swayed by stragglers.
    ctr_c = cpts.mean(0)
    loc = (cpts - ctr_c) @ axes.T
    along, radial = loc[:, 0], np.linalg.norm(loc[:, 1:], axis=1)

    # The radial cutoff must ADAPT to how fat the object is. A fixed cutoff
    # silently destroys the measurement on anything bulkier than a rod: an air
    # purifier's surface sits ~8 cm from its axis, so a 3 cm cutoff kept 391
    # stray interior points and reported a 0.4 cm object. Taking a high
    # percentile of the actual radial distribution rejects off-axis smear and
    # support-surface remnants while keeping the object's own surface, for a
    # thin bar and a wide cylinder alike.
    if args.axis_radius is not None:
        rcut = args.axis_radius
        how = f"within {rcut*100:.0f} cm of axis"
    else:
        rcut = float(np.percentile(radial, args.radial_pct))
        how = f"radial <= p{args.radial_pct:g} ({rcut*100:.1f} cm)"

    m = radial <= rcut
    if m.sum() >= max(50, 0.05 * len(cpts)):
        s = along[m]
        robust = np.percentile(s, 99.75) - np.percentile(s, 0.25)
        print(f"  {how}, 0.25-99.75 pct : {robust*100:5.1f} cm   ({m.sum():,} points)")
    else:
        robust = sor
        print(f"  ({how} kept only {m.sum():,} points — too few; "
              f"falling back to outlier-removed span)")

    # secondary dimensions for context
    ctr = cpts.mean(0)
    proj = (cpts - ctr) @ axes.T
    ext = proj.max(0) - proj.min(0)
    print(f"\n  oriented extent (cleaned)     : "
          f"{ext[0]*100:.1f} x {ext[1]*100:.1f} x {ext[2]*100:.1f} cm")

    best = robust  # headline: axis-restricted and trim-robust (see above)
    print(f"\n[MESH]  endpoint-to-endpoint    : {best*100:.1f} cm")

    if args.tape_cm:
        err = (best * 100 - args.tape_cm) / args.tape_cm * 100
        print(f"[TAPE]  measured by hand        : {args.tape_cm:.1f} cm")
        print(f"[ERROR] {err:+.1f} %  (tolerance +/-{args.pass_pct:.0f} %)")
        verdict = "PASS" if abs(err) <= args.pass_pct else "FAIL"
        print(f"\n=> METRIC-SCALE GATE: {verdict}")
    else:
        print("\n(pass --tape-cm <cm> to compute percent error and the gate verdict)")

    # ---- audit render: endpoints marked -----------------------------------
    spheres = []
    r = max(0.008, best * 0.02)
    for p, col in ((p_lo, [1, 0, 0]), (p_hi, [0, 1, 0])):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=r)
        s.translate(p)
        s.paint_uniform_color(col)
        s.compute_vertex_normals()
        spheres.append(s)

    ren = o3d.visualization.rendering.OffscreenRenderer(900, 700)
    ren.scene.set_background([0.05, 0.05, 0.07, 1.0])
    mp = o3d.visualization.rendering.MaterialRecord()
    mp.shader = "defaultUnlit"
    mp.point_size = 3.0
    ren.scene.add_geometry("obj", clean, mp)
    ms = o3d.visualization.rendering.MaterialRecord()
    ms.shader = "defaultLit"
    for i, s in enumerate(spheres):
        ren.scene.add_geometry(f"end{i}", s, ms)
    ren.scene.scene.set_sun_light([-0.5, -1, -0.5], [1, 1, 1], 75000)
    c = clean.get_axis_aligned_bounding_box().get_center()
    e = float(np.linalg.norm(clean.get_axis_aligned_bounding_box().get_extent()))
    # View PERPENDICULAR to the measured axis, so BOTH endpoint markers are
    # visible. Looking down the axis hides the far marker behind the object and
    # makes the audit useless.
    perp1, perp2 = axes[1], axes[2]
    imgs = []
    for d in (perp1, perp2):
        ren.scene.camera.look_at(c, c + d * e * 1.1 + axes[0] * e * 0.05,
                                 axes[2] if abs(np.dot(d, axes[2])) < 0.9 else axes[1])
        imgs.append(np.asarray(ren.render_to_image()))
    out = root / "renders" / f"{args.name}_measurement.png"
    o3d.io.write_image(str(out), o3d.geometry.Image(
        np.concatenate(imgs, axis=1)))
    print(f"\n[audit] endpoints rendered (red/green) -> {out}")
    print("        confirm both markers sit on the real ends of the object")


if __name__ == "__main__":
    main()
