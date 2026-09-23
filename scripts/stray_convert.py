# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
stray_convert.py — Normalize a raw Stray Scanner export into this pipeline's
documented internal format.

INPUT   raw/<name>/            (Stray Scanner export; see stray_format.py)
OUTPUT  processed/<name>/
    color/000000.png ...       Full RGB-resolution frames decoded from rgb.mp4.
    depth/000000.png ...        uint16 millimetre depth at LiDAR resolution.
    confidence/000000.png ...   uint8 ARKit confidence {0,1,2}.
    cameras.json                Nominal RGB + depth intrinsics, conventions.
    trajectory.json             Per-frame camera-to-world (OPENCV convention)
                                AND per-frame intrinsics.
    imu.csv                     Copied verbatim (acceleration is in g, not m/s^2).
    metadata.json               Schema-conformant stub; human fields = TODO.
    manifest.json               Provenance + assumptions + frame accounting.

DESIGN NOTES (learned from a real capture)
------------------------------------------
* PER-FRAME INTRINSICS. Real odometry.csv carries fx,fy,cx,cy per frame, which
  drift with autofocus (2.5% over one capture). We record them per frame and
  fall back to the static camera_matrix.csv only when absent.
* STREAMING VIDEO. rgb.mp4 is decoded frame-by-frame, never fully loaded — a
  1775-frame 1920x1440 capture would otherwise need ~15 GB of RAM.
* STRIDE. 60 fps handheld capture is heavily redundant; --stride keeps every Nth
  frame. TSDF fusion rarely benefits from more than a few hundred views, and
  full-resolution PNGs are large.
* FRAME ALIGNMENT. Counts can disagree (real capture: 1775 poses/depth vs 1774
  video frames). We align by index from frame 0 and truncate to the minimum,
  recording every count in manifest.json.

>>> STILL UNVERIFIED ON REAL DATA <<<
  The camera-to-world assumption and the ARKit->OpenCV axis flip. The reference
  capture had almost no camera motion, so it could not test them. Confirm with
  an ORBIT capture (phone moving around a stationary object), then update
  stray_format.py's [UNVERIFIED] block.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import imageio.v2 as imageio
from PIL import Image
from tqdm import tqdm

import stray_format as sf


def _list_frame_pngs(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.png"))


def _video_info(mp4: Path) -> tuple[int, int, int, float]:
    """(width, height, n_frames, fps) without loading the whole video."""
    r = imageio.get_reader(mp4)
    meta = r.get_meta_data()
    w, h = meta["size"]
    fps = float(meta.get("fps", 0.0))
    try:
        n = int(r.count_frames())
    except Exception:
        n = int(round(float(meta.get("duration", 0.0)) * fps))
    r.close()
    return int(w), int(h), n, fps


def convert(raw_dir: Path, out_dir: Path, name: str,
            stride: int = 1, max_frames: int | None = None) -> dict:
    raw_dir = raw_dir.resolve()
    notes: list[str] = []

    cam_csv = raw_dir / "camera_matrix.csv"
    odo_csv = raw_dir / "odometry.csv"
    mp4 = raw_dir / "rgb.mp4"
    depth_dir = raw_dir / "depth"
    conf_dir = raw_dir / "confidence"
    for p in (cam_csv, odo_csv, mp4, depth_dir):
        if not p.exists():
            raise FileNotFoundError(f"missing expected Stray file/dir: {p}")

    rgb_w, rgb_h, n_rgb, fps = _video_info(mp4)
    depth_files = _list_frame_pngs(depth_dir)
    conf_files = _list_frame_pngs(conf_dir) if conf_dir.exists() else []
    if not conf_files:
        notes.append("no confidence/ dir; confidence synthesized as all-high")
    d0 = np.array(Image.open(depth_files[0]))
    depth_h, depth_w = d0.shape[:2]
    if d0.dtype != np.uint16:
        notes.append(f"depth dtype is {d0.dtype}, expected uint16 — CHECK UNITS")

    odo = sf.read_odometry_csv(odo_csv)
    static_rgb_K = sf.read_camera_matrix_csv(cam_csv, rgb_w, rgb_h)

    # ---- frame accounting: align by index from 0, truncate to min ----------
    counts = {"rgb_video": n_rgb, "depth": len(depth_files),
              "odometry": len(odo),
              "confidence": len(conf_files) if conf_files else None}
    n_all = min(v for v in counts.values() if v is not None)
    if len({v for v in counts.values() if v is not None}) > 1:
        notes.append(f"frame-count mismatch {counts}; aligned by index from 0 "
                     f"and truncated to {n_all}")

    sel = list(range(0, n_all, stride))
    if max_frames is not None:
        sel = sel[:max_frames]
    sel_set = set(sel)
    if stride > 1 or (max_frames and len(sel) < n_all):
        notes.append(f"subsampled: stride={stride}, kept {len(sel)} of {n_all} frames")

    # ---- per-frame intrinsics ---------------------------------------------
    if odo.per_frame_K is not None:
        notes.append("using PER-FRAME intrinsics from odometry.csv "
                     "(static camera_matrix.csv kept as nominal)")
    else:
        notes.append("odometry.csv had no per-frame intrinsics; "
                     "using static camera_matrix.csv for every frame")

    def rgb_K_for(i: int) -> sf.Intrinsics:
        if odo.per_frame_K is None:
            return static_rgb_K
        fx, fy, cx, cy = odo.per_frame_K[i]
        return sf.Intrinsics(fx=float(fx), fy=float(fy), cx=float(cx),
                             cy=float(cy), width=rgb_w, height=rgb_h)

    for sub in ("color", "depth", "confidence"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # ---- stream the video, writing only selected frames --------------------
    reader = imageio.get_reader(mp4)
    last = max(sel)
    written = 0
    out_index: dict[int, int] = {}      # source frame index -> output index
    for src_i, frame in tqdm(enumerate(reader), total=last + 1,
                             desc=f"decode {name}"):
        if src_i > last:
            break
        if src_i not in sel_set:
            continue
        stem = sf.frame_stem(written)
        Image.fromarray(np.asarray(frame)[:, :, :3].astype(np.uint8)).save(
            out_dir / "color" / f"{stem}.png")
        shutil.copyfile(depth_files[src_i], out_dir / "depth" / f"{stem}.png")
        if conf_files:
            shutil.copyfile(conf_files[src_i], out_dir / "confidence" / f"{stem}.png")
        else:
            Image.fromarray(np.full((depth_h, depth_w), 2, np.uint8), "L").save(
                out_dir / "confidence" / f"{stem}.png")
        out_index[src_i] = written
        written += 1
    reader.close()

    # ---- trajectory (poses + per-frame intrinsics) -------------------------
    traj = []
    for src_i, out_i in sorted(out_index.items(), key=lambda kv: kv[1]):
        T = sf.arkit_c2w_to_opencv_c2w(odo.poses_arkit_c2w[src_i])
        rgbK = rgb_K_for(src_i)
        depthK = sf.rgb_K_to_depth_K(rgbK, depth_w, depth_h)
        traj.append({
            "index": out_i,
            "source_frame_index": src_i,
            "frame_id": int(odo.frame_ids[src_i]),
            "timestamp": float(odo.timestamps[src_i]),
            "camera_to_world": T.tolist(),          # OpenCV convention
            "world_to_camera": sf.opencv_c2w_to_extrinsic(T).tolist(),
            "rgb_intrinsics": rgbK.to_dict(),
            "depth_intrinsics": depthK.to_dict(),
        })

    if (raw_dir / "imu.csv").exists():
        shutil.copyfile(raw_dir / "imu.csv", out_dir / "imu.csv")
    else:
        notes.append("no imu.csv in source")

    nominal_depth_K = sf.rgb_K_to_depth_K(static_rgb_K, depth_w, depth_h)
    (out_dir / "cameras.json").write_text(json.dumps({
        "convention": {
            "camera_axes": "OpenCV (+X right, +Y down, +Z forward)",
            "world": "ARKit (+Y up, gravity-aligned, metric)",
            "pose": "trajectory.json camera_to_world uses THESE camera axes",
            "status": "VERIFIED on orbit capture 089138aafe — Stray's pose needs "
                      "NO axis flip; see stray_format.py",
        },
        "per_frame_intrinsics": odo.per_frame_K is not None,
        "nominal_rgb_intrinsics": static_rgb_K.to_dict(),
        "nominal_depth_intrinsics": nominal_depth_K.to_dict(),
        "depth_scale_mm_per_unit": sf.DEPTH_SCALE_MM_PER_UNIT,
        "imu_accel_units": sf.IMU_ACCEL_UNITS,
        "note": "Per-frame intrinsics live in trajectory.json; these are the "
                "static camera_matrix.csv values, for reference/fallback.",
    }, indent=2))

    (out_dir / "trajectory.json").write_text(json.dumps({
        "convention": "camera_to_world, OpenCV camera axes, world = ARKit (+Y up)",
        "frames": traj,
    }, indent=2))

    _write_metadata_stub(out_dir, name, static_rgb_K, nominal_depth_K, len(traj))

    manifest = {
        "internal_format_version": sf.INTERNAL_FORMAT_VERSION,
        "object_name": name,
        "source_raw_dir": str(raw_dir),
        "converted_utc": datetime.now(timezone.utc).isoformat(),
        "n_frames_written": len(traj),
        "frame_counts_seen": counts,
        "stride": stride,
        "rgb_resolution": [rgb_w, rgb_h],
        "depth_resolution": [depth_w, depth_h],
        "video_fps": fps,
        "per_frame_intrinsics": odo.per_frame_K is not None,
        "conversion_notes": notes,
        "pose_convention": "camera-to-world, OpenCV camera axes, NO axis flip "
                           "(VERIFIED on orbit capture 089138aafe)",
        "unverified": [],
        "converter": "stray_convert.py",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _write_metadata_stub(out_dir: Path, name: str, rgb_K, depth_K, n_frames) -> None:
    """Prefill machine-known fields; leave human fields as TODO."""
    stub = {
        "schema_version": "1.0.0",
        "object_id": name,
        "object": {
            "category": "TODO", "material": "TODO",
            "deformable": None, "approx_size_cm": None, "notes": "",
        },
        "capture_conditions": {
            "lighting": "TODO", "background": "TODO",
            "device": "iPhone (LiDAR) via Stray Scanner",
            "capture_style": "TODO",
        },
        "camera_intrinsics": {"rgb": rgb_K.to_dict(), "depth": depth_K.to_dict()},
        "frames": {"count": int(n_frames)},
        "license": "CC-BY-4.0",
        "provenance": {"pipeline": "stray_convert.py",
                       "internal_format_version": sf.INTERNAL_FORMAT_VERSION},
    }
    (out_dir / "metadata.json").write_text(json.dumps(stub, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--name", required=True, help="object/recording name under raw/")
    ap.add_argument("--raw", default=None, help="raw dir (default: <root>/raw/<name>)")
    ap.add_argument("--out", default=None, help="output (default: <root>/processed/<name>)")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth frame (60fps capture is very redundant)")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    raw_dir = Path(args.raw) if args.raw else root / "raw" / args.name
    out_dir = Path(args.out) if args.out else root / "processed" / args.name

    m = convert(raw_dir, out_dir, args.name, args.stride, args.max_frames)
    print(f"[ok] wrote {m['n_frames_written']} frames -> {out_dir}")
    print(f"     rgb={m['rgb_resolution']} depth={m['depth_resolution']} "
          f"per_frame_K={m['per_frame_intrinsics']}")
    for n in m["conversion_notes"]:
        print(f"       note: {n}")
    for u in m["unverified"]:
        print(f"       UNVERIFIED: {u}")


if __name__ == "__main__":
    main()
