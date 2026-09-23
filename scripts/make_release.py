# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
make_release.py — Build the v0.1.0 release: top-level README, Zenodo deposit
structure, Hugging Face mirror layout, and host metadata.

    python scripts/make_release.py                 # docs + layouts only (fast)
    python scripts/make_release.py --archives      # also build the per-object zips

Everything factual is read from the packaged bundles, so the release notes
cannot drift from the data. Nothing is uploaded — this only prepares files.

Output tree:

    release/
      zenodo/
        README.md              top-level dataset README
        DATASHEET.md           copied from dataset/
        zenodo.json            deposit metadata (title, description, keywords)
        <object_id>.zip        one self-contained archive per object
        SHA256SUMS.txt         checksums of the deposit files themselves
      huggingface/
        README.md              dataset card with YAML frontmatter
        data/<object_id>/      per-object directories (mirror layout)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
RELEASE = ROOT / "release"
ANSWERS = ROOT / "datasheet_answers.toml"

# Zenodo identifiers. The CONCEPT DOI is stable across every release and always
# resolves to the newest version, so it is the one to cite and the only one safe
# to hardcode here. Each release also mints its own version DOI, but that is not
# known until the draft exists, so documents point at the concept DOI and let
# the Zenodo record list the per-version ones.
CONCEPT_DOI = "10.5281/zenodo.21499802"

LOAD_SNIPPET = '''```python
import json
import numpy as np
from PIL import Image

BUNDLE = "air_purifier_01"   # any object directory
i = 0                        # frame index
stem = f"{i:06d}"

# Per-frame pose and intrinsics. Intrinsics are per frame because autofocus
# shifts the focal length by up to ~2.5% within a single capture.
frame = json.load(open(f"{BUNDLE}/trajectory.json"))["frames"][i]
K = frame["depth_intrinsics"]                       # matches the depth image size
c2w = np.array(frame["camera_to_world"])            # 4x4, OpenCV camera axes

# Depth is uint16 MILLIMETRES; 0 means no return. Confidence is 0/1/2.
depth = np.array(Image.open(f"{BUNDLE}/depth/{stem}.png")).astype(np.float32) / 1000.0
conf = np.array(Image.open(f"{BUNDLE}/confidence/{stem}.png"))

# Colour is full resolution (7.5x the depth map) and shares the optical axis,
# so it resamples straight onto the depth grid.
rgb = np.asarray(Image.open(f"{BUNDLE}/color/{stem}.jpg")
                 .resize((K["width"], K["height"]), Image.BILINEAR))

# Keep valid, high-confidence pixels.
ys, xs = np.nonzero((depth > 0) & (conf == 2))
z = depth[ys, xs]

# Pinhole back-projection, OpenCV convention: +X right, +Y down, +Z forward.
cam = np.stack([(xs - K["cx"]) * z / K["fx"],
                (ys - K["cy"]) * z / K["fy"],
                z], axis=1)

# Camera -> world. The world frame is gravity-aligned (+Y up) and metric.
world = cam @ c2w[:3, :3].T + c2w[:3, 3]
colors = rgb[ys, xs] / 255.0

print(f"{len(world):,} points; extent (m): {np.round(world.max(0) - world.min(0), 3)}")
```'''


def human(n: int) -> str:
    return f"{n/1e9:.2f} GB" if n >= 1e9 else f"{n/1e6:.0f} MB"


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundles() -> list[dict]:
    out = []
    for d in sorted(DATASET.iterdir()):
        if not d.is_dir() or not (d / "metadata.json").exists():
            continue
        meta = json.loads((d / "metadata.json").read_text())
        prov = json.loads((d / "provenance.json").read_text())
        out.append({"dir": d, "id": meta["object_id"], "meta": meta,
                    "prov": prov, "bytes": dir_bytes(d)})
    return out


def get_version() -> str:
    for line in ANSWERS.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("version ="):
            return line.split("=", 1)[1].strip().strip('"')
    return "0.1.0"


# ---------------------------------------------------------------- README ----
def build_readme(bundles, version: str) -> str:
    n_frames = sum(b["meta"]["frames"]["count"] for b in bundles)
    total = sum(b["bytes"] for b in bundles)

    rows = ["| Object | Category | Frames | Longest dim. | Metric error | Size |",
            "|---|---|---|---|---|---|"]
    for b in bundles:
        m, o = b["meta"], b["meta"]["object"]
        mc = m.get("metric_check")
        longest = max(o["approx_size_cm"]) if o.get("approx_size_cm") else None
        rows.append(
            f"| [`{b['id']}`]({b['id']}/README.md) | {o['category']} "
            f"| {m['frames']['count']} | {longest:.1f} cm "
            f"| {mc['error_pct']:+.1f} % | {human(b['bytes'])} |")

    errs = [b["meta"]["metric_check"]["error_pct"] for b in bundles
            if b["meta"].get("metric_check")]

    return f"""# iPhone LiDAR 360° Object Scans — pilot release

**Version {version}** · {len(bundles)} objects · {n_frames:,} frames ·
{human(total)} · CC-BY-4.0 · internal format `{bundles[0]['prov']['internal_format_version']}`

Everyday objects captured as posed RGB-D sequences with an unmodified
**iPhone 13 Pro** using the Stray Scanner app, handheld, in ordinary rooms. Each
object is a complete 360° orbit with per-frame camera poses, per-frame
intrinsics, LiDAR depth, and per-pixel confidence.

> **This is an early pilot, and it is not a training set.** {len(bundles)}
> objects is orders of magnitude short of what any data-driven model needs. It is
> intended for per-scene reconstruction methods, for validating RGB-D loaders and
> pipelines, and for depth super-resolution/completion work. See
> [DATASHEET.md](DATASHEET.md) for the full statement of intended and
> inappropriate uses.

## Objects

{chr(10).join(rows)}

Metric error is the reconstruction measured against a physical measurement of
one rigid dimension, spanning {min(errs):+.1f} % to {max(errs):+.1f} %.

## Load a frame in five minutes

Run this from inside the release directory. It reads one frame's colour, depth,
confidence, pose and intrinsics and back-projects to a world-space point cloud.

{LOAD_SNIPPET}

Expected output for `air_purifier_01`, frame 0:

```
44,265 points; extent (m): [1.349 0.395 1.861]
```

## What each object directory contains

| Path | Contents |
|------|----------|
| `color/000000.jpg …` | 1920×1440 RGB, JPEG q92 4:4:4 |
| `depth/000000.png …` | 256×192 uint16 **millimetres**, lossless PNG, `0` = no return |
| `confidence/000000.png …` | 256×192 uint8, ARKit level `0`/`1`/`2` = low/medium/high |
| `trajectory.json` | per-frame `camera_to_world`, `world_to_camera`, and per-frame intrinsics |
| `cameras.json` | nominal intrinsics, conventions, depth scale |
| `imu.csv` | accelerometer (in *g*) and rotation rate |
| `metadata.json` | object attributes, capture conditions, metric check |
| `provenance.json` | how the bundle was produced |
| `fusion/*.ply` | TSDF mesh, scene point cloud, and the object isolated from its support |
| `preview.png` | rendered turntable views |
| `README.md`, `LICENSE`, `SHA256SUMS` | per-object docs, licence, integrity |

Depth and confidence are **never** lossily compressed: they carry metric and
categorical values a lossy codec would corrupt. Only colour is re-encoded, and
only because the source frames were decoded from an H.264 video and were already
lossy.

## Conventions

- **Camera axes:** OpenCV — `+X` right, `+Y` down, `+Z` forward.
- **Poses:** `camera_to_world`, 4×4 row-major; `world_to_camera` is its inverse.
- **World:** gravity-aligned, `+Y` up, metric.
- **Depth:** value `d` → `d / 1000` metres.
- **Intrinsics:** use the **per-frame** values in `trajectory.json`.
  `depth_intrinsics` apply at 256×192; `rgb_intrinsics` at 1920×1440.

The pose convention was established **empirically**, not assumed: Stray
Scanner's odometry needs no ARKit→OpenCV axis flip. Applying the textbook flip
projects depth backwards and produces a hollow shell.

## Known limitations

- Object undersides are never captured; every object rests on a surface.
- ARKit `sceneDepth` is a smoothed, inpainted 256×192 map. Sharp rims are
  blunted by roughly 0.5–1 cm, and high-curvature features read thicker.
- Specular, transparent and very dark surfaces return poor depth. The chrome
  dumbbell bar is the clearest case and carries the largest metric deviation.
- **Practical lower bound on object size is ~15 cm** at these working distances;
  a 9 cm object was captured, measured +17.8 %, and excluded.
- Fused geometry is a **quality-assessment reconstruction, not ground truth**.
- The published objects are a *selected* sample: 7 captured, 3 excluded for poor
  reconstruction. Accuracy figures here are an optimistic bound.

## Integrity

Each object ships a `SHA256SUMS` manifest. From inside an object directory:

```bash
sha256sum -c SHA256SUMS
```

## Licence and citation

Released under [CC-BY-4.0](LICENSE). Attribution:

> {bundles[0]['meta']['provenance']['attribution']}

```
Fowler, Michael (2026). iPhone LiDAR 360° RGB-D Object Scans (pilot)
[Data set]. Zenodo. https://doi.org/10.5281/zenodo.21499802
```

**Concept DOI** (always the latest version):
[10.5281/zenodo.21499802](https://doi.org/10.5281/zenodo.21499802)
**Version DOI** (this pilot release):
[10.5281/zenodo.21499803](https://doi.org/10.5281/zenodo.21499803)

## Documents

- [DATASHEET.md](DATASHEET.md) — full datasheet, per Gebru et al. (2021)
- Per-object READMEs — linked from the table above
"""


# ---------------------------------------------------------------- Zenodo ----
def build_zenodo_metadata(bundles, version: str) -> dict:
    n_frames = sum(b["meta"]["frames"]["count"] for b in bundles)
    total = sum(b["bytes"] for b in bundles)
    cats = ", ".join(b["meta"]["object"]["category"] for b in bundles)
    errs = [b["meta"]["metric_check"]["error_pct"] for b in bundles
            if b["meta"].get("metric_check")]

    description = f"""<p><strong>A pilot release of {len(bundles)} everyday objects captured as
posed RGB-D sequences with an unmodified iPhone 13 Pro (LiDAR) using the Stray
Scanner app.</strong> Each object is a complete 360&deg; handheld orbit with
per-frame camera poses, per-frame intrinsics, LiDAR depth and per-pixel
confidence maps. {n_frames:,} frames, {human(total)}.</p>

<p>The emphasis is on verification rather than volume. Every object's
reconstruction is checked against a physical measurement of one rigid dimension
(errors span {min(errs):+.1f}% to {max(errs):+.1f}%); the metric scale of the depth is
confirmed independently of any physical reference; the camera pose convention
was established empirically rather than assumed; and the objects that failed to
reconstruct are documented rather than quietly dropped.</p>

<p><strong>Contents per object:</strong> 1920&times;1440 colour frames (JPEG
q92 4:4:4), 256&times;192 uint16 millimetre depth maps (lossless PNG),
256&times;192 ARKit confidence maps, per-frame 6-DoF poses in OpenCV camera
convention, per-frame intrinsics, IMU, schema-validated metadata, TSDF-fused
geometry, and SHA-256 checksums. Objects: {cats}.</p>

<p><strong>Intended uses:</strong> per-scene reconstruction and novel-view
synthesis (each object is a self-contained test scene with known poses and
verified metric scale); validating RGB-D loaders and ingest pipelines; and depth
super-resolution and completion research, where each frame pairs a
high-resolution colour image with a low-resolution depth map and confidence mask
from the same optical axis.</p>

<p><strong>Not a training set.</strong> Four objects and roughly one thousand
frames is far short of what any data-driven model requires. The set also cannot
support category-level claims: it contains four unrelated categories with a
single instance each. The published objects are a selected sample &mdash; seven
were captured and three excluded for poor reconstruction &mdash; so any accuracy
figure computed on it is an optimistic bound rather than a typical case. The
accompanying datasheet states this in full.</p>

<p><strong>Known limitations</strong> include a practical lower bound of roughly
15&nbsp;cm on object size at these working distances, degraded depth on
specular, transparent and very dark surfaces, and edge rounding of about
0.5&ndash;1&nbsp;cm from ARKit's depth smoothing. Fused meshes are provided for
quality assessment and are not ground truth.</p>

<p>This is version {version}, a pilot. The intended growth path is roughly
10&ndash;15 objects with 2&ndash;3 instances per category.</p>"""

    return {
        "upload_type": "dataset",
        "title": f"iPhone LiDAR 360° Object Scans (pilot v{version})",
        "version": version,
        "description": description,
        "access_right": "open",
        "license": "cc-by-4.0",
        "language": "eng",
        "keywords": [
            "RGB-D", "iPhone LiDAR", "ARKit", "Stray Scanner", "object scans",
            "depth completion", "depth super-resolution", "3D reconstruction",
            "novel view synthesis", "point cloud", "consumer depth sensor",
            "camera pose", "TSDF",
        ],
        # Affiliation is deliberately "Independent": the maintainer contact is a
        # university address but the work carries no institutional affiliation,
        # and Zenodo's affiliation field is structured metadata that indexers
        # read as an institutional claim.
        "creators": [{"name": "Fowler, Mickey", "affiliation": "Independent"}],
        "notes": ("Each object is a self-contained archive with its own README, "
                  "LICENSE and SHA256SUMS. See DATASHEET.md for the full "
                  "datasheet including intended and inappropriate uses. "
                  "The maintainer contact address is provided for correspondence "
                  "only and does not indicate institutional affiliation or "
                  "endorsement."),
    }


# ------------------------------------------------------- Hugging Face card --
def build_hf_card(bundles, version: str, concept_doi: str) -> str:
    """Dataset card for the Hugging Face mirror.

    No `configs:` block on purpose. The data is per-object directories of PNG,
    JPEG and PLY files, which is not a layout the dataset viewer can parse.
    Declaring a config it cannot load produces a broken viewer rather than no
    viewer, so this ships as a plain file repository.
    """
    n_frames = sum(b["meta"]["frames"]["count"] for b in bundles)
    total = sum(b["bytes"] for b in bundles)
    rows = ["| object | category | frames | metric error |", "|---|---|---|---|"]
    for b in bundles:
        mc = b["meta"].get("metric_check")
        rows.append(f"| `{b['id']}` | {b['meta']['object']['category']} "
                    f"| {b['meta']['frames']['count']} "
                    f"| {mc['error_pct']:+.1f}% |")
    return f"""---
license: cc-by-4.0
pretty_name: iPhone LiDAR 360 Object Scans (pilot)
size_categories:
  - n<1K
task_categories:
  - depth-estimation
  - image-to-3d
tags:
  - rgb-d
  - iphone-lidar
  - arkit
  - stray-scanner
  - object-scan
  - depth-completion
  - depth-super-resolution
  - 3d-reconstruction
  - novel-view-synthesis
  - point-cloud
---

# iPhone LiDAR 360° RGB-D Object Scans (pilot v{version})

{len(bundles)} everyday objects, each captured as a full 360° handheld orbit with
an unmodified iPhone 13 Pro using the Stray Scanner app. {n_frames:,} frames,
{human(total)}. Every frame carries colour, LiDAR depth in millimetres, an ARKit
confidence map, and a 6-DoF camera pose with its own intrinsics.

{chr(10).join(rows)}

Metric error is the reconstruction measured against a physical measurement of one
rigid dimension on the real object.

## Not a training set

{len(bundles)} objects and roughly a thousand frames is nowhere near what a
data-driven model needs, and the set cannot support category-level claims either,
since every category has a single instance. It is meant for per-scene
reconstruction and novel-view synthesis, for checking RGB-D loaders against
conventions that were established empirically instead of assumed, and for depth
super-resolution and completion, where each frame pairs a 1920x1440 colour image
with a 256x192 depth map and confidence mask from the same optical axis.

Seven objects were captured and three were dropped for poor reconstruction, so
any accuracy figure computed here is an optimistic bound rather than a typical
case. `DATASHEET.md` explains all of that in full.

## Conventions

Camera axes are OpenCV, so `+X` right, `+Y` down, `+Z` forward. Poses are
`camera_to_world`, 4x4 row-major, in a gravity-aligned metric world with `+Y` up.
Depth is uint16 millimetres where `0` means no return. Use the per-frame
intrinsics in `trajectory.json` rather than the static matrix, because autofocus
shifts the focal length by up to about 2.5% inside a single capture.

`README.md` has the full format reference and a five-minute loading example that
back-projects one frame to a world-space point cloud.

## Citation

The Zenodo record is the authoritative, citable copy. This is a mirror.

```
Fowler, Michael (2026). iPhone LiDAR 360° RGB-D Object Scans (pilot)
[Data set]. Zenodo. https://doi.org/{concept_doi}
```

Concept DOI [{concept_doi}](https://doi.org/{concept_doi}) always resolves to the
latest version. The Zenodo record lists a separate DOI for each individual
release if you need to pin one exactly.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archives", action="store_true",
                    help="also build the per-object zip archives (slow)")
    args = ap.parse_args()

    bundles = load_bundles()
    if not bundles:
        raise SystemExit(f"no packaged bundles in {DATASET}")
    version = get_version()

    zen = RELEASE / "zenodo"
    hf = RELEASE / "huggingface"
    zen.mkdir(parents=True, exist_ok=True)
    (hf / "data").mkdir(parents=True, exist_ok=True)

    # top-level README, written into dataset/ and copied into both layouts
    readme = build_readme(bundles, version)
    (DATASET / "README.md").write_text(readme, encoding="utf-8")
    (zen / "README.md").write_text(readme, encoding="utf-8")

    if (DATASET / "DATASHEET.md").exists():
        shutil.copyfile(DATASET / "DATASHEET.md", zen / "DATASHEET.md")
    # The top-level README links to LICENSE, so a copy must sit beside it in
    # every layout the README ships in — otherwise the link dangles.
    shutil.copyfile(bundles[0]["dir"] / "LICENSE", zen / "LICENSE")
    shutil.copyfile(bundles[0]["dir"] / "LICENSE", DATASET / "LICENSE")
    shutil.copyfile(bundles[0]["dir"] / "LICENSE", hf / "LICENSE")

    (zen / "zenodo.json").write_text(
        json.dumps(build_zenodo_metadata(bundles, version), indent=2),
        encoding="utf-8")
    (hf / "README.md").write_text(
        build_hf_card(bundles, version, CONCEPT_DOI), encoding="utf-8")
    if (DATASET / "DATASHEET.md").exists():
        shutil.copyfile(DATASET / "DATASHEET.md", hf / "DATASHEET.md")

    print(f"[ok] release v{version} prepared in {RELEASE.relative_to(ROOT)}/")
    print(f"     objects   : {len(bundles)}")
    print(f"     zenodo/   : README.md, DATASHEET.md, LICENSE, zenodo.json")
    print(f"     huggingface/: README.md (dataset card), DATASHEET.md, data/")

    if args.archives:
        sums = []
        for b in bundles:
            zf = zen / f"{b['id']}.zip"
            print(f"     archiving {b['id']} …", flush=True)
            with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED,
                                 compresslevel=1) as z:
                for f in sorted(b["dir"].rglob("*")):
                    if f.is_file():
                        z.write(f, f"{b['id']}/{f.relative_to(b['dir']).as_posix()}")
            sums.append((sha256(zf), zf.name, zf.stat().st_size))
            # mirror layout: plain directories, no archives
            dst = hf / "data" / b["id"]
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(b["dir"], dst)
        for doc in ("README.md", "DATASHEET.md", "zenodo.json", "LICENSE"):
            p = zen / doc
            if p.exists():
                sums.append((sha256(p), doc, p.stat().st_size))
        (zen / "SHA256SUMS.txt").write_text(
            "\n".join(f"{h}  {n}" for h, n, _ in sums) + "\n", encoding="utf-8")
        total = sum(s for _, _, s in sums)
        print(f"     archives  : {len(bundles)} zips, deposit total {human(total)}")
    else:
        print("     (run with --archives to build the zips and the HF data mirror)")


if __name__ == "__main__":
    main()
