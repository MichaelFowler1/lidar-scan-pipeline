# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
verify_bundle.py — Validate a published bundle AS A CONSUMER would.

    python scripts/verify_bundle.py dataset/air_purifier_01

Everything else in this repo checks the data using the pipeline that produced
it, which cannot catch the worst kind of dataset bug: documentation that
disagrees with the data. Someone downloading this has no access to our code —
only the files and the README. So this script deliberately imports NOTHING from
the pipeline (no stray_format, no shared constants) and reimplements loading
from scratch, following only what the bundle's own README and cameras.json
claim:

  * colour/depth/confidence frames pair up by filename index
  * depth is uint16 millimetres, 0 = invalid
  * confidence is uint8 in {0,1,2}
  * depth intrinsics apply at depth resolution
  * trajectory.json holds camera_to_world in OpenCV axes (+X right, +Y down,
    +Z forward), and world_to_camera is its inverse

The decisive test is geometric. Two frames from opposite sides of the orbit are
unprojected into world coordinates using only the documented convention. If the
documentation is right they land on the same physical surface. If a consumer
would have to guess — a transposed matrix, a flipped axis, millimetres that are
really metres — the clouds separate and this fails.

Exit code 0 = a consumer can load this correctly from the docs alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OK, BAD = "  ok  ", " FAIL "


class Report:
    def __init__(self) -> None:
        self.fails = 0

    def check(self, cond: bool, label: str, detail: str = "") -> bool:
        print(f"[{OK if cond else BAD}] {label}" + (f" — {detail}" if detail else ""))
        if not cond:
            self.fails += 1
        return cond


def load_intrinsics(d: dict):
    return d["fx"], d["fy"], d["cx"], d["cy"], d["width"], d["height"]


def unproject(depth_mm: np.ndarray, K, c2w: np.ndarray, stride: int = 2):
    """Depth map -> world points, using ONLY the documented convention."""
    fx, fy, cx, cy, w, h = K
    d = depth_mm[::stride, ::stride].astype(np.float64) / 1000.0   # mm -> m
    ys, xs = np.nonzero(d > 0)
    z = d[ys, xs]
    xs = xs * stride
    ys = ys * stride
    # OpenCV pinhole: +X right, +Y down, +Z forward
    cam = np.stack([(xs - cx) * z / fx, (ys - cy) * z / fy, z], axis=1)
    return (c2w[:3, :3] @ cam.T).T + c2w[:3, 3]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle")
    ap.add_argument("--skip-checksums", action="store_true")
    args = ap.parse_args()
    B = Path(args.bundle)
    r = Report()

    print(f"== consumer-side validation: {B}\n")

    # ---- files a consumer is promised ----------------------------------
    required = ["README.md", "LICENSE", "metadata.json", "provenance.json",
                "cameras.json", "trajectory.json", "SHA256SUMS"]
    for f in required:
        r.check((B / f).exists(), f"{f} present")
    for sub in ("color", "depth", "confidence"):
        r.check((B / sub).is_dir(), f"{sub}/ present")

    color = sorted((B / "color").glob("*"))
    depth = sorted((B / "depth").glob("*.png"))
    conf = sorted((B / "confidence").glob("*.png"))
    traj = json.loads((B / "trajectory.json").read_text())["frames"]
    cams = json.loads((B / "cameras.json").read_text())

    r.check(len(color) == len(depth) == len(conf) == len(traj),
            "frame counts agree across all four streams",
            f"colour {len(color)}, depth {len(depth)}, conf {len(conf)}, poses {len(traj)}")

    # frames must pair by index, which is how the README says to use them
    stems = lambda ps: [p.stem for p in ps]
    r.check(stems(color) == stems(depth) == stems(conf),
            "colour/depth/confidence filenames correspond one-to-one")

    # ---- documented encodings actually hold ------------------------------
    d0 = np.array(Image.open(depth[0]))
    r.check(d0.dtype == np.uint16, "depth is uint16 as documented", str(d0.dtype))
    c0 = np.array(Image.open(conf[0]))
    uniq = set(np.unique(c0).tolist())
    r.check(c0.dtype == np.uint8 and uniq <= {0, 1, 2},
            "confidence is uint8 in {0,1,2}", f"observed {sorted(uniq)}")

    dK = load_intrinsics(cams.get("nominal_depth_intrinsics") or cams["depth_intrinsics"])
    r.check((dK[5], dK[4]) == d0.shape[:2],
            "depth intrinsics match the depth image size",
            f"K says {dK[4]}x{dK[5]}, image is {d0.shape[1]}x{d0.shape[0]}")

    # depth values must be plausible METRES once scaled — catches a unit error
    v = d0[d0 > 0] / 1000.0
    r.check(0.05 < np.median(v) < 5.0,
            "depth in millimetres gives a sane working distance",
            f"median {np.median(v):.3f} m")

    # ---- poses: internally consistent ------------------------------------
    f0 = traj[0]
    c2w = np.array(f0["camera_to_world"])
    w2c = np.array(f0["world_to_camera"])
    r.check(np.allclose(c2w @ w2c, np.eye(4), atol=1e-6),
            "world_to_camera is the inverse of camera_to_world")
    R = c2w[:3, :3]
    r.check(np.allclose(R @ R.T, np.eye(3), atol=1e-6) and
            np.isclose(np.linalg.det(R), 1.0, atol=1e-6),
            "pose rotation is orthonormal, right-handed",
            f"det = {np.linalg.det(R):.6f}")
    r.check(all("rgb_intrinsics" in f and "depth_intrinsics" in f for f in traj),
            "every frame carries its own intrinsics, as documented")

    # ---- THE decisive test: does the documented convention reconstruct? ---
    n = len(traj)
    pairs = [(0, n // 2), (n // 4, 3 * n // 4)]
    best = None
    for a, b in pairs:
        Ka = load_intrinsics(traj[a]["depth_intrinsics"])
        Kb = load_intrinsics(traj[b]["depth_intrinsics"])
        Pa = unproject(np.array(Image.open(depth[a])), Ka,
                       np.array(traj[a]["camera_to_world"]))
        Pb = unproject(np.array(Image.open(depth[b])), Kb,
                       np.array(traj[b]["camera_to_world"]))
        if len(Pa) < 50 or len(Pb) < 50:
            continue
        # overlap of the two clouds' bounding volumes
        lo = np.maximum(Pa.min(0), Pb.min(0))
        hi = np.minimum(Pa.max(0), Pb.max(0))
        overlap = np.all(hi > lo)
        # centroid separation relative to scene size
        sep = np.linalg.norm(Pa.mean(0) - Pb.mean(0))
        scale = np.linalg.norm(Pa.max(0) - Pa.min(0))
        ratio = sep / scale if scale else 9.9
        best = (overlap, ratio) if best is None else best
        r.check(bool(overlap) and ratio < 0.6,
                f"frames {a} and {b} land on the same scene when loaded from the docs",
                f"centroid separation {ratio:.2f} x scene size")

    # ---- metadata sanity a consumer would rely on ------------------------
    meta = json.loads((B / "metadata.json").read_text())
    r.check(meta.get("license") == "CC-BY-4.0", "licence recorded in metadata")
    r.check((B / "LICENSE").stat().st_size > 10000,
            "LICENSE contains the full legal text",
            f"{(B / 'LICENSE').stat().st_size} bytes")
    todo = json.dumps(meta).upper().count("TODO")
    r.check(todo == 0, "no TODO placeholders left in metadata", f"{todo} found")
    txt = " ".join((B / f).read_text(errors="ignore")
                   for f in ("README.md", "metadata.json", "provenance.json"))
    leaked = [p for p in ("/home/", "/mnt/", "C:\\Users", "/Users/") if p in txt]
    r.check(not leaked, "no local filesystem paths published", str(leaked))
    r.check("{" not in (B / "README.md").read_text().replace("{0,1,2}", ""),
            "README has no unfilled template placeholders")

    # ---- integrity --------------------------------------------------------
    if not args.skip_checksums:
        bad = []
        for line in (B / "SHA256SUMS").read_text().splitlines():
            want, _, rel = line.partition("  ")
            f = B / rel
            if not f.exists():
                bad.append(rel + " (missing)")
                continue
            h = hashlib.sha256()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != want:
                bad.append(rel)
        r.check(not bad, f"all {len(color)*3 + 8} checksums verify",
                f"{len(bad)} bad" if bad else "")

    print()
    if r.fails:
        print(f"=> {r.fails} CHECK(S) FAILED — a consumer could not rely on this bundle")
        return 1
    print("=> bundle is self-describing: loadable from its own documentation alone")
    return 0


if __name__ == "__main__":
    sys.exit(main())
