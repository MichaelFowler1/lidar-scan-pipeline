# {OBJECT_ID} — 360° LiDAR object scan

A single-object RGB-D scan captured with an iPhone 13 Pro (LiDAR) using the
[Stray Scanner](https://apps.apple.com/app/stray-scanner/id1557051662) app.
Format inspired by [WildRGB-D](https://wildrgbd.github.io/). This bundle is
self-contained: everything needed to use it is in this directory, and the
dataset-level datasheet accompanies the release.

## Contents

| Path | Description |
|------|-------------|
| `color/000000.{COLOR_EXT} …`      | RGB frames, full camera resolution — {COLOR_ENCODING} |
| `depth/000000.png …`      | uint16 depth in **millimetres**, LiDAR resolution (always lossless PNG) |
| `confidence/000000.png …` | ARKit confidence per depth pixel: `0`=low, `1`=medium, `2`=high |
| `cameras.json`            | RGB + depth intrinsics; camera convention |
| `trajectory.json`         | Per-frame camera-to-world pose (**OpenCV** convention) |
| `imu.csv`                 | Raw IMU stream (accel + rotation rate) |
| `metadata.json`           | Object attributes + capture conditions (schema-validated) |
| `provenance.json`         | How this bundle was produced (source, stride, conventions) |
| `fusion/mesh.ply`         | TSDF-fused mesh (quality preview, not a deliverable ground truth) |
| `fusion/pointcloud.ply`   | Fused colored point cloud (full scene) |
| `fusion/object_cropped.ply` | The object isolated from its support surface |
| `preview.png`             | Rendered turntable views of the isolated object |
| `SHA256SUMS`              | Integrity manifest for every file above |

## Conventions (read before using the poses)

- **Camera axes:** OpenCV — `+X` right, `+Y` down, `+Z` forward (camera looks `+Z`).
- **Poses:** `trajectory.json.frames[i].camera_to_world` is a 4×4 row-major matrix
  mapping camera coordinates to world. `world_to_camera` is its inverse (what most
  fusion/NeRF code wants as the extrinsic).
- **World frame:** ARKit world — `+Y` up, gravity-aligned, metric (metres).
- **Depth:** value `d` (uint16) → `d / 1000` metres. `0` = invalid/no return.
  Depth and confidence are **always lossless PNG** — they carry metric and
  categorical values that a lossy codec would silently corrupt. Only the colour
  frames are re-encoded.
- **Depth ↔ RGB:** depth is registered to the RGB camera; use `depth_intrinsics`
  with depth-resolution images, or downsample RGB to depth resolution.

## Object

- **Category:** {CATEGORY}
- **Material:** {MATERIAL}
- **Deformable:** {DEFORMABLE}
- **Approx. size:** {SIZE_CM} cm

## Capture conditions

- **Lighting:** {LIGHTING}
- **Background:** {BACKGROUND}
- **Device:** {DEVICE}
- **Style:** {CAPTURE_STYLE}
- **Frames:** {FRAME_COUNT}

## Known limitations

These are inherent to iPhone/ARKit LiDAR capture and are present in this scan.
They are documented rather than hidden so you can judge fitness for your use.

- **Edges are rounded and high-curvature features are bloated.** ARKit's
  `sceneDepth` is a smoothed, inpainted 256×192 map. At the ~0.5 m working
  distance one depth pixel covers ≈2.6 mm, and the smoothing spans several
  pixels, so sharp rims and thin edges are blunted by roughly **0.5–1 cm**.
  Disc- and plate-like features read thicker and more rounded than they are.
- **Torn boundaries and floating fragments** appear at the edges of the capture
  volume, where a surface was seen by only one or two views and never
  corroborated. The fused scene contains ~90 disconnected clusters; the object
  itself is the dominant one. Use `fusion/object_cropped.ply` (already isolated,
  support surface removed) rather than the raw scene if you want the object.
- **Specular and dark surfaces return poor depth.** Chrome, gloss black and
  glass are unreliable LiDAR targets and show dropout or noise.
- **Depth resolution is 256×192**, 7.5× coarser than the RGB frames. Fine
  surface detail comes from the RGB, not the geometry.
- **This is not ground truth.** `fusion/*.ply` is a TSDF reconstruction for
  quality assessment, not a metrology-grade model. Metric scale has been
  checked against a tape measure on a rigid dimension (see below), but local
  accuracy varies across the surface.

## Metric-scale check

| | |
|---|---|
| Dimension checked | {METRIC_DIMENSION} |
| Measured in mesh | {METRIC_MESH_CM} cm |
| Measured by tape | {METRIC_TAPE_CM} cm |
| Error | {METRIC_ERROR} |

## License

Released under **CC-BY-4.0**. If you use this scan, please attribute:
> {ATTRIBUTION_LINE}

## Reproduce the fused preview

```bash
python scripts/verify_fusion.py --name {OBJECT_ID}
```
