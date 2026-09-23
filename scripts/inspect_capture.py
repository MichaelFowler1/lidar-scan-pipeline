# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
inspect_capture.py — QC a raw Stray Scanner capture BEFORE processing it.

Run this the moment a capture lands. It reports the actual on-disk format and,
crucially, judges whether the capture is even USABLE for pose-based TSDF fusion.

    python scripts/inspect_capture.py --raw /path/to/<recording>

WHY THIS EXISTS
---------------
The first real capture in this project was an object rotated IN THE HAND in
front of a nearly stationary phone. TSDF fusion with ARKit poses assumes the
opposite: a STATIC scene and a MOVING camera. That capture could never have
reconstructed, and it cost a full processing cycle to discover. This tool
catches that failure mode in seconds by measuring how far the camera actually
travelled and how much of the object it orbited.

A GOOD object capture: phone orbits a stationary object, ~0.3-0.5 m away,
covering as close to 360 degrees of azimuth as possible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import imageio.v2 as imageio
from PIL import Image

import stray_format as sf

OK, WARN, BAD = "[ok]", "[warn]", "[BAD]"


def _fmt(v, n=3):
    return np.round(v, n).tolist()


def inspect(raw: Path, sample: int = 12) -> int:
    print(f"== capture: {raw}")
    problems = 0

    # ---------------- files ------------------------------------------------
    need = ["camera_matrix.csv", "odometry.csv", "rgb.mp4"]
    for f in need:
        if not (raw / f).exists():
            print(f"{BAD} missing {f}")
            return 1
    depth_files = sorted((raw / "depth").glob("*.png"))
    conf_files = sorted((raw / "confidence").glob("*.png"))
    if not depth_files:
        print(f"{BAD} no depth/*.png")
        return 1

    # ---------------- video ------------------------------------------------
    r = imageio.get_reader(raw / "rgb.mp4")
    meta = r.get_meta_data()
    rgb_w, rgb_h = meta["size"]
    fps = float(meta.get("fps", 0))
    try:
        n_rgb = int(r.count_frames())
    except Exception:
        n_rgb = -1
    r.close()

    odo = sf.read_odometry_csv(raw / "odometry.csv")
    d0 = np.array(Image.open(depth_files[0]))
    dh, dw = d0.shape[:2]

    print(f"\n-- format --")
    print(f"   rgb        : {rgb_w}x{rgb_h} @ {fps:.2f} fps, {n_rgb} frames")
    print(f"   depth      : {dw}x{dh}, dtype={d0.dtype}, {len(depth_files)} files")
    print(f"   confidence : {len(conf_files)} files")
    print(f"   odometry   : {len(odo)} rows, per-frame intrinsics="
          f"{odo.per_frame_K is not None}")

    if d0.dtype != np.uint16:
        print(f"{BAD} depth dtype {d0.dtype} != uint16 — depth units suspect")
        problems += 1
    if abs((rgb_w / dw) - (rgb_h / dh)) > 1e-6:
        print(f"{WARN} rgb/depth aspect mismatch — intrinsic rescale may be wrong")
        problems += 1
    else:
        print(f"{OK} rgb is exactly {rgb_w/dw:.2f}x depth, aspect matches")

    counts = {"rgb": n_rgb, "depth": len(depth_files), "odometry": len(odo),
              "confidence": len(conf_files)}
    if len({v for v in counts.values() if v > 0}) > 1:
        spread = max(counts.values()) - min(v for v in counts.values() if v > 0)
        lvl = OK if spread <= 2 else WARN
        print(f"{lvl} frame counts differ {counts} (converter truncates to min)")

    # ---------------- intrinsics ------------------------------------------
    static_K = sf.read_camera_matrix_csv(raw / "camera_matrix.csv", rgb_w, rgb_h)
    print(f"\n-- intrinsics --")
    print(f"   static camera_matrix.csv: fx={static_K.fx:.2f} cx={static_K.cx:.2f} "
          f"cy={static_K.cy:.2f}")
    if odo.per_frame_K is not None:
        fx = odo.per_frame_K[:, 0]
        print(f"   per-frame fx: {fx.min():.2f}..{fx.max():.2f} "
              f"(spread {100*(fx.max()-fx.min())/fx.mean():.2f}% — autofocus)")

    # ---------------- depth stats -----------------------------------------
    idxs = list(range(0, len(depth_files), max(1, len(depth_files) // sample)))
    zeros, meds = [], []
    fg_dists, fg_high = [], []
    conf_hist = np.zeros(3)
    for i in idxs:
        d = np.array(Image.open(depth_files[i]))
        zeros.append((d == 0).mean())
        v = d[d > 0]
        if v.size:
            meds.append(np.median(v))
        if i < len(conf_files):
            c = np.array(Image.open(conf_files[i]))
            # Only score confidence where depth is VALID; background with no
            # return is confidence 0 by construction and would skew the stat.
            cv = c[d > 0]
            for k in range(3):
                conf_hist[k] += (cv == k).sum()
            # FOREGROUND = the nearest fifth of the depth. For an object scan
            # that is the object itself. Scene-wide medians hide a subject that
            # is too close or returns unusable depth, which is exactly how a
            # capture can pass QC and still fail to reconstruct.
            if v.size > 50:
                thr = np.percentile(v, 20)
                fg = (d > 0) & (d <= thr)
                if fg.sum() > 20:
                    fg_dists.append(np.median(d[fg]))
                    fg_high.append((c[fg] == 2).mean())
    med_m = float(np.median(meds)) / 1000.0
    print(f"\n-- depth --")
    print(f"   invalid(0) pixels : {100*np.mean(zeros):.1f}%")
    print(f"   median depth      : {med_m:.3f} m  (assuming millimetres)")
    if conf_hist.sum():
        p = 100 * conf_hist / conf_hist.sum()
        print(f"   confidence low/med/high: {p[0]:.1f}% / {p[1]:.1f}% / {p[2]:.1f}%")
        if p[2] < 40:
            print(f"{WARN} less than 40% high-confidence depth — expect a noisy fuse")
            problems += 1
    if med_m < 0.20:
        print(f"{WARN} scene is very close ({med_m:.2f} m). ARKit LiDAR is "
              f"unreliable below ~0.25 m; back off a little.")
        problems += 1
    elif med_m > 2.0:
        print(f"{WARN} scene is far ({med_m:.2f} m) — object will be low-res.")
        problems += 1
    else:
        print(f"{OK} working distance looks sane for an object scan")

    # ---- the SUBJECT specifically, not the scene average ------------------
    if fg_dists:
        fg_d = float(np.median(fg_dists)) / 1000.0     # raw values are millimetres
        fg_h = float(np.median(fg_high))
        print(f"   nearest subject   : {fg_d:.3f} m, {100*fg_h:.0f}% high-confidence")
        if fg_d < 0.25:
            print(f"{WARN} THE SUBJECT IS TOO CLOSE ({fg_d:.2f} m). ARKit LiDAR is")
            print("      unreliable below ~0.25 m: depth over the object gets")
            print("      smoothed into whatever it is sitting on, so it fuses into")
            print("      a flat mound instead of a solid object.")
            print("      FIX: shoot from 0.35-0.5 m, or scan a larger object.")
            problems += 1
        if fg_h < 0.5:
            print(f"{WARN} Only {100*fg_h:.0f}% of the subject's depth is")
            print("      high-confidence. Confidence filtering will discard most of")
            print("      it. Typical causes: transparent/glossy/dark surfaces (glass,")
            print("      chrome, gloss black) which LiDAR handles badly.")
            print("      FIX: prefer matte, opaque, light-coloured objects.")
            problems += 1

    # ---------------- camera motion (the important part) -------------------
    P = odo.poses_arkit_c2w[:, :3, 3]
    R = odo.poses_arkit_c2w[:, :3, :3]
    centroid = P.mean(0)
    radius = np.linalg.norm(P - centroid, axis=1)
    path = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())

    # rotation range relative to first frame
    angs = []
    for i in range(0, len(R), max(1, len(R) // 200)):
        Rrel = R[0].T @ R[i]
        angs.append(np.degrees(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))))
    rot_max = float(np.max(angs))

    # azimuth coverage about the gravity (world +Y) axis
    d = P - centroid
    az = np.degrees(np.arctan2(d[:, 2], d[:, 0])) % 360.0
    occupied = np.zeros(36, bool)                 # 10-degree bins
    occupied[(az // 10).astype(int)] = True
    coverage = occupied.sum() * 10

    # The decisive number is the orbit radius RELATIVE to how far away the
    # subject is. A real orbit around an object at distance D sweeps positions
    # spanning roughly +-D, so radius/D ~ 1. A phone held still while the object
    # is turned in the hand gives radius/D ~ 0, no matter how long the capture
    # ran. (Path length is NOT a reliable signal: pose jitter accumulated over
    # 1775 frames inflated it to 0.92 m in a capture that never left a 4 cm ball.)
    ratio = radius.mean() / med_m if med_m > 0 else 0.0
    coverage_trustworthy = ratio >= 0.3

    print(f"\n-- camera motion --")
    print(f"   path length      : {path:.2f} m  (includes pose jitter; not decisive)")
    print(f"   orbit radius     : mean {radius.mean():.3f} m, max {radius.max():.3f} m")
    print(f"   radius / distance: {ratio:.2f}   (want >~0.7 for a true orbit)")
    print(f"   bbox of positions: {_fmt(P.max(0)-P.min(0))} m")
    print(f"   rotation vs frame0: max {rot_max:.1f} deg")
    print(f"   azimuth coverage : {coverage} of 360 deg"
          + ("" if coverage_trustworthy else "  (MEANINGLESS at this radius — jitter)"))

    # ---------------- verdict ---------------------------------------------
    print(f"\n-- verdict --")
    fatal = False
    if ratio < 0.3 and rot_max < 45:
        print(f"{BAD} The camera never orbited: it stayed within "
              f"{radius.mean():.3f} m of one spot while the subject sat "
              f"{med_m:.2f} m away (ratio {ratio:.2f}), turning only "
              f"{rot_max:.0f} deg.")
        print("      This is the signature of an OBJECT ROTATED IN THE HAND in")
        print("      front of a stationary phone. Pose-based TSDF fusion assumes a")
        print("      STATIC scene and a MOVING camera, so it cannot reconstruct it:")
        print("      the object moves in world coordinates and will smear away,")
        print("      leaving only the static background.")
        print("      FIX: put the object down and walk the phone around it.")
        fatal = True
    elif not coverage_trustworthy:
        print(f"{BAD} Orbit radius {radius.mean():.3f} m is tiny next to the "
              f"{med_m:.2f} m working distance (ratio {ratio:.2f}).")
        print("      Not enough parallax to reconstruct. Orbit wider.")
        fatal = True
    elif coverage < 120:
        print(f"{WARN} Only {coverage} deg of azimuth covered — a partial arc, not")
        print("      a 360 scan. The far side of the object will be missing.")
        problems += 1
    elif coverage < 300:
        print(f"{WARN} {coverage} deg of azimuth — usable, but not a full orbit.")
        problems += 1
    else:
        print(f"{OK} {coverage} deg azimuth coverage over a {radius.mean():.2f} m "
              f"orbit — good geometry for fusion.")

    if radius.mean() < 0.1 and not fatal:
        print(f"{WARN} orbit radius {radius.mean():.2f} m is very small.")
        problems += 1

    if fatal:
        print("\n=> UNUSABLE for object reconstruction. Re-capture.")
        return 2
    if problems:
        print(f"\n=> Usable, with {problems} caveat(s) above.")
        return 1
    print("\n=> Looks good. Proceed with stray_convert.py.")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="path to a Stray recording folder")
    ap.add_argument("--sample", type=int, default=12,
                    help="how many frames to sample for depth stats")
    args = ap.parse_args()
    raise SystemExit(inspect(Path(args.raw), args.sample))


if __name__ == "__main__":
    main()
