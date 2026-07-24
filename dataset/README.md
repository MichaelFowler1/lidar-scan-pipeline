# iPhone LiDAR 360° Object Scans — pilot release

**Version 0.2.0** · 5 objects · 1,359 frames ·
1.40 GB · CC-BY-4.0 · internal format `1.1.0`

Everyday objects captured as posed RGB-D sequences with an unmodified
**iPhone 13 Pro** using the Stray Scanner app, handheld, in ordinary rooms. Each
object is a complete 360° orbit with per-frame camera poses, per-frame
intrinsics, LiDAR depth, and per-pixel confidence.

> **This is an early pilot, and it is not a training set.** 5
> objects is orders of magnitude short of what any data-driven model needs. It is
> intended for per-scene reconstruction methods, for validating RGB-D loaders and
> pipelines, and for depth super-resolution/completion work. See
> [DATASHEET.md](DATASHEET.md) for the full statement of intended and
> inappropriate uses.

## Objects

| Object | Category | Frames | Longest dim. | Metric error | Size |
|---|---|---|---|---|---|
| [`air_purifier_01`](air_purifier_01/README.md) | air_purifier | 247 | 35.5 cm | -3.4 % | 284 MB |
| [`creatine_tub_01`](creatine_tub_01/README.md) | supplement_container | 257 | 15.0 cm | +2.7 % | 290 MB |
| [`dumbbell_spinlock_01`](dumbbell_spinlock_01/README.md) | dumbbell | 253 | 53.1 cm | -5.0 % | 266 MB |
| [`glasses_case_01`](glasses_case_01/README.md) | glasses_case | 262 | 17.8 cm | -3.8 % | 236 MB |
| [`xbox_controller_01`](xbox_controller_01/README.md) | game_controller | 340 | 15.2 cm | +3.0 % | 325 MB |

Metric error is the reconstruction measured against a physical measurement of
one rigid dimension, spanning -5.0 % to +3.0 %.

## Load a frame in five minutes

Run this from inside the release directory. It reads one frame's colour, depth,
confidence, pose and intrinsics and back-projects to a world-space point cloud.

```python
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
```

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

> Michael Fowler (2026), CC-BY-4.0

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
