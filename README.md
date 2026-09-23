# lidar-scan-pipeline

Turn iPhone LiDAR captures into clean, verified, publishable 360° RGB-D object
scans.

[![DOI](https://img.shields.io/badge/dataset%20DOI-10.5281%2Fzenodo.21499802-blue)](https://doi.org/10.5281/zenodo.21499802)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/data-CC--BY--4.0-lightgrey)](LICENSE-DATA-CC-BY-4.0.txt)

This takes a recording from the [Stray Scanner](https://apps.apple.com/app/stray-scanner/id1557051662)
iOS app and turns it into a documented dataset bundle: per-frame colour, LiDAR
depth in millimetres, ARKit confidence maps, per-frame 6-DoF poses and
intrinsics, fused geometry, schema-validated metadata, and checksums. The output
format takes its cues from [WildRGB-D](https://wildrgbd.github.io/).

The thing that makes it different from a pile of conversion scripts is that it
checks its own work. Capture geometry is screened before processing, the pose
convention was established empirically rather than assumed, depth scale is
verified against the camera trajectory with no physical reference needed, every
object is measured against a real-world dimension, and each finished bundle is
validated the way an outside consumer would load it.

## What's here

| | |
|---|---|
| **Dataset** | [10.5281/zenodo.21499802](https://doi.org/10.5281/zenodo.21499802) (4 objects, 1,019 frames, CC-BY-4.0) |
| **Writeup** | [What actually breaks when you scan objects with an iPhone LiDAR](writeup/what-breaks-iphone-lidar.md) |
| **Datasheet** | [dataset/DATASHEET.md](dataset/DATASHEET.md), following Gebru et al. (2021) |
| **Build log** | [SETUP.md](SETUP.md), every finding and fix in order |

If you only read one thing, read the writeup. It covers the five problems that
cost me the most time, including a pose-convention bug that fails silently and
produces a plausible-looking mesh with a hole where the object should be.

## The pipeline

```
 iPhone + Stray Scanner
        |  export
        v
   raw/<object>/            camera_matrix.csv, odometry.csv, imu.csv,
        |                   rgb.mp4, depth/, confidence/
        |  inspect_capture.py     screen the capture before you spend time on it
        |  stray_convert.py       normalise, per-frame intrinsics, pose conversion
        v
 processed/<object>/        color/ depth/ confidence/ + cameras.json,
        |                   trajectory.json, metadata.json, manifest.json
        |  verify_fusion.py       TSDF fusion, mesh, preview render
        |  crop_object.py         isolate the object from its support surface
        |  measure_object.py      metric gate against a physical measurement
        v
   dataset/<object>/        packaged, CC-BY-4.0, checksummed, datasheet
```

## Quick start

Runs end to end on synthetic data, so you can try it without a capture:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
bash run_demo.sh
```

That generates a synthetic capture in Stray Scanner's exact layout, converts it,
fuses it, and reports reconstruction error against known ground truth (about
3.8 mm). It's also the regression test.

With a real capture, drop the exported folder into `raw/<object>/` and:

```bash
python scripts/inspect_capture.py --raw raw/<object>    # 0 = good, 2 = re-shoot
python scripts/stray_convert.py  --name <object> --stride 10
python scripts/verify_fusion.py  --name <object>
python scripts/crop_object.py    --name <object>
python scripts/measure_object.py --name <object> --tape-cm <measured>
python scripts/package_dataset.py --name <object> --object-id <slug> ...
```

## Scripts

| Script | What it does |
|---|---|
| `inspect_capture.py` | Screens a raw capture. Catches the failure modes before you process anything. |
| `stray_convert.py` | Stray export to normalised format. Streams the video, uses per-frame intrinsics. |
| `verify_fusion.py` | TSDF fusion, mesh and point cloud, offscreen preview render. |
| `crop_object.py` | Isolates the object from its support surface, deterministically. |
| `measure_object.py` | Measures the longest rigid dimension and gates it against a physical measurement. |
| `package_dataset.py` | Builds a publishable bundle. Refuses to publish with TODOs or leaked local paths. |
| `verify_bundle.py` | Validates a finished bundle the way a downloader would, importing nothing from this pipeline. |
| `verify_metric_scale.py` | Confirms depth scale with no physical reference. |
| `resolve_pose_convention.py` | Re-derives the pose convention from data if reconstructions look wrong. |
| `make_datasheet.py` / `make_release.py` | Regenerate the datasheet and build Zenodo and Hugging Face layouts. |
| `make_synthetic_capture.py` | Generates a synthetic Stray capture for testing. |
| `test_leak_guard.py` | Unit tests for the path-leak guard. |

## Capture protocol

This matters more than any setting:

- Put the object down and leave it still, then walk the phone around it. Do not
  hold the object and rotate it. Pose-based fusion assumes a static scene, so a
  hand-turned object reconstructs as background smear.
- Stay 0.35 to 0.5 m away. ARKit depth gets unreliable below about 0.25 m.
- Objects should be about 15 cm or larger, matte and opaque. Glass, chrome and
  gloss black return poor depth.
- Orbit at roughly object height, not steeply from above, or the vertical walls
  reconstruct badly.
- Cover as close to a full 360° as you can.
- Measure one real dimension so you can run the metric gate.

## Conventions

- Camera axes are OpenCV: `+X` right, `+Y` down, `+Z` forward.
- Poses are `camera_to_world`, 4x4 row-major. `world_to_camera` is the inverse.
- World frame is gravity-aligned, `+Y` up, metric.
- Depth is uint16 millimetres, `0` means no return.
- Use the per-frame intrinsics in `trajectory.json`, not the static matrix.
  Autofocus moves the focal length by up to about 2.5% within one capture.

Stray Scanner's poses need no ARKit to OpenCV axis flip. Applying the usual flip
projects depth backwards. `scripts/stray_format.py` is the single source of
truth for the format and carries the measurements that established it.

## Environment

Built on WSL2 Ubuntu 24.04 with Python 3.12, PyTorch 2.13 and Open3D 0.19 on an
RTX 3080. Exact versions are in `requirements.lock.txt`. Nothing here needs a
GPU except the optional Gaussian Splatting path in `docs/`.

## License

Everything in this repository from this change on is under the
[PolyForm Noncommercial License 1.0.0](LICENSE), except the dataset material
described below. Earlier commits were released under the MIT License and stay
under it. In plain terms: it is free for
any noncommercial purpose, and for schools and universities, public research
organizations, government institutions and charities, whatever their funding.
Commercial use needs a license from the author: ask through
[the issue tracker](https://github.com/MichaelFowler1/lidar-scan-pipeline/issues). Anyone who
passes on a copy has to pass on the license and the `Required Notice:` line in
[NOTICE](NOTICE). This is a plain summary; the LICENSE file is what governs.

The published dataset isn't part of this change. It stays under CC-BY-4.0, and
so do the dataset docs in `dataset/` that ship with it. That licence text is in
`LICENSE-DATA-CC-BY-4.0.txt`. If you use the dataset, cite it as:

```
Fowler, Michael (2026). iPhone LiDAR 360° RGB-D Object Scans (pilot)
[Data set]. Zenodo. https://doi.org/10.5281/zenodo.21499802
```
