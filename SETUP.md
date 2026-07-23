# SETUP.md — environment build log & reproduction

Everything installed for **Phase 1 (environment + scaffolding)**, in order, so
you (or a fresh machine) can reproduce it. Dataset content is **not** built yet.

## Host / hardware (measured 2026-07-20)

| Thing | Value |
|-------|-------|
| GPU | NVIDIA GeForce RTX 3080, **10 GB** VRAM |
| Driver | 610.74 |
| Driver's max CUDA | **13.3** (back-compatible with older CUDA runtimes) |
| Windows | 11 Home 26200 |
| WSL | WSL2, distro **Ubuntu 24.04.4 LTS** (`wsl -d Ubuntu`), user `mickey` |
| GPU in WSL | passthrough working (`nvidia-smi` runs inside WSL) |
| System Python | 3.12.3 |
| Disk (WSL ext4) | ~931 GB free |

### Why WSL2 + WSL-native filesystem
Open3D / Nerfstudio / CUDA are far smoother on Linux, and GPU passthrough already
works. The project lives at `~/lidar-scan-pipeline` **inside** WSL (ext4), not on
`/mnt/c`, because ext4 IO is many times faster for large frame/point-cloud data.
Reach it from Windows at
`\\wsl.localhost\Ubuntu\home\mickey\lidar-scan-pipeline`.

## Environment constraints found (important)

- **No passwordless `sudo`** in this WSL session → could not `apt install`
  anything. Not needed for Phase 1: torch/open3d/etc. are pip wheels.
- **`cmake` not installed** and **no CUDA toolkit (`nvcc`)**. Fine for Phase 1
  (all wheels are prebuilt). Only Nerfstudio/gsplat need them — see
  `docs/NERFSTUDIO_SPLATFACTO.md`; that step needs your sudo.

## Reproduce Phase 1

```bash
# 1. From Windows, enter WSL Ubuntu
wsl -d Ubuntu
cd ~ && mkdir -p lidar-scan-pipeline && cd lidar-scan-pipeline

# 2. Python venv (no conda; system python 3.12)
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip setuptools wheel

# 3. PyTorch (CUDA). The default PyPI Linux wheel is CUDA-enabled and bundles
#    its own runtime; the 610.74 / CUDA 13.3 driver back-supports it.
.venv/bin/pip install torch numpy

# 4. Open3D + converter/verifier support libs.
#    opencv-python-HEADLESS avoids libGL/apt deps; imageio-ffmpeg bundles a
#    static ffmpeg so reading Stray's rgb.mp4 needs no system ffmpeg.
.venv/bin/pip install open3d imageio imageio-ffmpeg pillow scipy tqdm \
                      jsonschema opencv-python-headless

# 5. Freeze exact versions
.venv/bin/pip freeze > requirements.lock.txt
```

Exact resolved versions are pinned in `requirements.lock.txt`. Key ones from
this build:

| Package | Version |
|---------|---------|
| torch | **2.13.0+cu130** (CUDA build 13.0) |
| open3d | **0.19.0** |
| numpy | 2.5.1 |
| scipy | 1.18.0 |
| imageio / imageio-ffmpeg | 2.37.4 / 0.6.0 (ffmpeg 7.0.2 bundled) |
| opencv-python-headless | 5.0.0.93 |
| pillow | 12.3.0 |
| jsonschema | 4.26.0 |

To restore an identical env: `.venv/bin/pip install -r requirements.lock.txt`.

## Verification performed (all PASSED)

| Check | Result |
|-------|--------|
| `torch.cuda.is_available()` + GPU matmul on 3080 | PASS |
| Open3D geometry + TSDF API | PASS |
| Open3D **EGL headless** offscreen render (no display) | PASS |
| `stray_format.py` self-test (quaternion↔matrix, ARKit↔OpenCV round-trip) | PASS |
| Synthetic capture generated in exact Stray layout | PASS |
| Converter raw→normalized (pose conversion, intrinsic rescale) | PASS |
| TSDF fusion vs synthetic ground truth | **chamfer ≈ 3.85 mm** |
| metadata schema + example + converter stub validate (Draft 2020-12) | PASS |
| Nerfstudio `transforms.json` export (structure only) | PASS |

The ~3.85 mm chamfer on the synthetic object confirms the pose convention,
intrinsic rescaling, and depth-unit handling are correct **end to end** — the
parts most likely to be silently wrong when ingesting Stray data.

## Full smoke test

```bash
bash run_demo.sh   # self-test → synth capture → convert → fuse → render+GT check
```

---

# Phase 2 — validation against a REAL capture (2026-07-20)

Reference capture: `d6786a0ccf` (iPhone w/ LiDAR, Stray Scanner), 1775 frames.
No new packages were installed; Phase 2 was code-only.

## What the real format actually is (measured, not assumed)

| Item | Reality |
|------|---------|
| `camera_matrix.csv` | 3×3, `fx=fy=1519.9283`, `cx=963.3362`, `cy=722.7852`. **No trailing newline.** |
| `odometry.csv` | **15 columns**: `timestamp, frame, x, y, z, qx, qy, qz, qw, fx, fy, cx, cy, distortion_center_x, distortion_center_y` |
| Per-frame intrinsics | Present, and they **drift with autofocus**: fx 1492.17–1530.09 (**2.50 %**). Static K ≈ their mean (−0.00 %). |
| `timestamp` | Device **uptime** seconds (503430.xx), not epoch. |
| `frame` | Zero-padded string (`000000`). |
| `distortion_center_*` | **Empty** — treat as absent. |
| depth | 256×192 **uint16 millimetres** — confirmed metrically (object at raw 168 → 0.168 m unprojects to a physically correct size). 0 % invalid pixels here. |
| confidence | 256×192 uint8, **{0,1,2}** confirmed. |
| RGB | 1920×1440 @ 59.97 fps, exactly **7.5×** depth, identical aspect → intrinsic rescale is valid. |
| `imu.csv` | Header as assumed, but acceleration is in **g** (‖a‖≈0.976), not m/s². |
| Frame counts | poses/depth/confidence = **1775**, rgb.mp4 = **1774** (encoder drops a trailing partial frame). |

**Confirmed correct from Phase 1:** depth = uint16 mm, depth 256×192, confidence
{0,1,2}, scalar-last quaternion, depth↔RGB pure intrinsic rescale.

## Mismatches found and fixed

| # | Phase 1 behaviour | Fix |
|---|-------------------|-----|
| 1 | Parsed 9 columns; silently discarded per-frame intrinsics | `read_odometry_csv` now returns an `Odometry` dataclass incl. `per_frame_K`; converter writes **per-frame** rgb+depth intrinsics into `trajectory.json`; fusion uses them per frame |
| 2 | **Loaded every RGB frame into RAM** (~15 GB for this capture) | Video is now **streamed** frame-by-frame |
| 3 | No frame subsampling — 1774 full-res PNGs | Added `--stride` / `--max-frames` (60 fps handheld is very redundant) |
| 4 | Count mismatch handled implicitly | Explicit rule: **align by index from frame 0, truncate to min**, record all counts in `manifest.json` |
| 5 | IMU documented as m/s² | Corrected to **g**, recorded in `cameras.json` |
| 6 | Synthetic generator wrote 9-column odometry | Now writes the real **15-column** layout with autofocus jitter, so tests exercise the real parse path |

Internal format version bumped **1.0.0 → 1.1.0**.

## POSE CONVENTION — RESOLVED (orbit capture `089138aafe`, 2026-07-20)

**Stray's odometry pose needs NO axis flip.** It is already camera-to-world with
OpenCV-style camera axes (+X right, +Y down, +Z forward).

The original Phase 1 assumption — the textbook ARKit/OpenGL→OpenCV flip
`S = diag(1,-1,-1,1)` — was **wrong**. It projected depth *backwards*: every
camera placed its points behind itself, so the scene scattered into a hollow
shell around the camera orbit with a **hole exactly where the object was**
(0 % of fused points within 15 cm of the orbit centre).

Measured by the new `scripts/resolve_pose_convention.py`, which scores all four
candidate readings by cross-view point-cloud agreement on real depth:

| hypothesis | pair agreement | points near orbit centre | |
|---|---|---|---|
| `noflip` — `T_arkit` | **2.8 mm** | **10.5 %** | ✅ correct |
| `inv_flip` — `inv(T) @ S` | 3.9 mm | 9.3 % | |
| `flip` — `T @ S` | 6.2 mm | **0.0 %** | ❌ the old assumption |
| `inv_noflip` — `inv(T)` | 6.5 mm | 4.4 % | |

After the fix, the fused scene renders from real camera poses in correct
alignment with the photographs (keyboard, desk edges, wall all register).
`stray_format.py` now sets `POSE_CAMERA_AXIS_CORRECTION = I` and is tagged
`[VERIFIED]`; `manifest.json` records the convention instead of a warning.

## New tool: `inspect_capture.py` — run this FIRST on every capture

```bash
python scripts/inspect_capture.py --raw /path/to/<recording>
# exit 0 = good, 1 = usable with caveats, 2 = UNUSABLE, re-capture
```

Reports format, intrinsic drift, depth/confidence health and camera geometry,
then judges orbit suitability. The decisive metric is **orbit radius ÷ working
distance** (want ≳0.7); path length is explicitly *not* trusted, because pose
jitter over 1775 frames inflated it to 0.92 m in a capture that never left a
4 cm ball. On the reference capture it correctly returns **exit 2**.

## Capture protocol (what actually works)

- Put the object **down**; it must stay still. **Walk the phone around it.**
- Distance **0.3–0.5 m** (ARKit LiDAR is unreliable below ~0.25 m).
- Cover as near **360°** of azimuth as possible; add a second, higher pass.
- Do **not** hold the object and turn it — pose-based fusion cannot use that.
- Measure one real dimension with a ruler for the metric check.

## Verified this phase

| Check | Result |
|-------|--------|
| `stray_format` self-test incl. 15-column odometry round-trip | PASS |
| Synthetic end-to-end regression after refactor | PASS, chamfer **3.88 mm** |
| Real capture ingestion (stride 12 → 148 frames) | PASS, per-frame K active, mismatch recorded |
| Streaming decode (no 15 GB blow-up) | PASS, 191 MB output |
| `inspect_capture.py` on real capture | **exit 2 (UNUSABLE)** — correct |
| `inspect_capture.py` on synthetic orbit | exit 0 — correct |
| TSDF fusion on real capture | Ran; produced the predicted **smeared 0.66×0.66×0.88 m background blob**, no coherent object — confirming the capture diagnosis |

## Capture 2 (`089138aafe`, Vitamin D3 bottle) — what it did and didn't prove

**Proved:** the orbit was real (radius 0.131 m, 360° azimuth, 180° rotation) and
it resolved the pose convention. The desk, keyboard and wall now reconstruct
coherently and reproject in alignment with the source photographs.

**Did not produce a usable object scan.** The bottle fuses into a flat mound
merged with the desk. Causes, in order of importance:

1. **Subject too close — ~0.16–0.19 m.** Below ARKit LiDAR's reliable ~0.25 m
   minimum. ARKit `sceneDepth` is a smoothed/inpainted 256×192 map; at that
   range a small object has no depth discontinuity against its support surface,
   so TSDF averages the two together.
2. **Low confidence on the object.** The bottle region is confidence 0, so
   `--min-confidence 2` discarded it outright. Re-fusing at 0 and 1 recovered
   only noise.
3. **Hostile material.** Amber *glass* body plus a glossy metal cap — both are
   poor LiDAR targets.
4. Object is small (~10 cm) relative to the depth map's effective resolution.

`inspect_capture.py` now measures the **nearest subject** distance and its
confidence separately from the scene median (this capture passed QC on the
scene median of 0.279 m while the subject itself sat at 0.16 m). It now warns:
*"THE SUBJECT IS TOO CLOSE (0.16 m)"*.

## Capture guidance, revised

- Distance **0.35–0.5 m** from the object — not closer.
- Object **≥15 cm**, **matte and opaque**. Avoid glass, chrome, gloss black.
- Give the object separation from its support (raise it, or use a contrasting
  surface) so depth has a real discontinuity to resolve.
- Keep the phone orbiting; aim for radius ÷ distance ≳ 0.7.

---

# Capture 3 (`25203c8932`, spinlock dumbbell) — SUCCESS

First capture to pass QC with **no warnings at all**:

| Metric | Value |
|---|---|
| Nearest subject | **0.504 m** (above the ~0.25 m LiDAR floor) |
| Subject confidence | **85 % high** |
| Orbit radius | 0.393 m, radius ÷ distance **0.65** |
| Azimuth coverage | **360°**, 179.7° rotation |
| Frames | 3537 → 253 at `--stride 14` |

**The object reconstructs correctly.** Bar and both weight plates are clearly
resolved and cleanly separated from the rug. Rendering the fused mesh from real
camera poses reprojects in pixel-accurate alignment with the source photographs
across all views — independent confirmation that poses, intrinsics and depth
scaling are all correct.

**Measured (oriented extent, PCA — not the axis-aligned box, which inflates for
a diagonally-placed object): 53.5 × 19.8 × 11.2 cm.** Awaiting a ruler
measurement to close the metric check.

What made the difference vs capture 2: object ~4× larger, **0.5 m instead of
0.16 m**, and a matte textured support surface.

## Packaging (`package_dataset.py`) — built

Reconstruction being correct unblocked the final step.

```bash
python scripts/package_dataset.py --name object02 \
    --object-id dumbbell_spinlock_01 --category dumbbell \
    --material "..." --deformable false --size 53.5 19.8 11.2 \
    --lighting "..." --background "..." --capture-style "..." \
    --attribution "..."
```

Produces `dataset/<object_id>/`: `color/ depth/ confidence/`, `cameras.json`,
`trajectory.json`, `imu.csv`, schema-validated `metadata.json`, `fusion/*.ply`
(incl. the isolated object), `preview.png`, filled `README.md`, `LICENSE`
(CC-BY-4.0), `provenance.json`, and `SHA256SUMS`.

It **refuses to publish** if `metadata.json` still holds `TODO` placeholders or
fails schema validation — an unlabelled dataset is worse than no dataset.
Verified: refusal path works; real run produced **770 files / 834 MB**, and
`sha256sum -c SHA256SUMS` passes on all 770.

---

# Phase 2 status log

| Gate | Status |
|------|--------|
| Format: depth units, resolutions, per-frame intrinsics | ✅ verified on real exports |
| Pose convention (no axis flip) | ✅ verified, `resolve_pose_convention.py` |
| QC subject-distance / confidence check | ✅ verified (catches captures 1 and 2) |
| First real object reconstructed | ✅ dumbbell, reprojects pixel-accurately |
| **Metric-scale measurement** | ✅ **PASS (−4.4 %)** |

# ✅ PHASE 2 COMPLETE (2026-07-21)

Metric gate: mesh **53.4 cm** vs measured **55.9 cm** (22″, iOS Measure app)
→ **−4.4 %**, inside the ±5 % tolerance.

### Caveats recorded honestly

* The hand measurement moved **73.4 → 66.0 → 61.5 → 58.4 → 55.9 cm** over five
  attempts. Only the last was instrumented; the earlier ones were eyeball
  estimates against phone lengths. The gate is judged on the instrumented value,
  but the sequence converging toward the mesh figure is noted.
* **The iOS Measure app runs on the same ARKit LiDAR stack as this pipeline**,
  so it is *not* a fully independent check of ARKit-derived scale. A tape
  measure would be. Independence instead comes from `verify_metric_scale.py`,
  which validates depth against VIO/IMU camera motion — a different physical
  channel — and lands exactly at scale 1.00.
* The residual −4.4 % has the right sign and magnitude for **chrome end-cap
  dropout** (the mesh stopping ~1–2 cm short at each tip), which is documented
  as a limitation in the object README rather than tuned away.

### Supporting evidence for the mesh (53.4 cm)

* **Independent metric check** (`verify_metric_scale.py`). Poses held at ARKit's
  true metres, depth rescaled by a sweep of factors; cross-view disagreement is
  minimised **exactly at scale 1.00** and rises symmetrically either side
  (0.90→8.3 mm, **1.00→7.2 mm**, 1.10→9.4 mm, 1.30→17.3 mm). Cameras moved a
  real 10.7 cm between paired frames. An 8.6 % short mesh would have put the
  minimum near 1.09, not 1.00.
* **Estimator stability.** 53.1–53.5 cm across radial cutoffs from 1.5 cm to
  20 cm, with percentile trimming. Points lying within 1.5 cm of the fitted bar
  axis — the shaft itself, 5,768 of them — span 53.5 cm.
* Cross-view agreement 2.8 mm; mesh reprojects onto the photos pixel-accurately.

### Known systematic (documented, not corrected)

The bar's tips are **chrome with dark end caps** — poor LiDAR targets. Depth
drops out over the last 1–2 cm at each end, so the mesh reads slightly short
while the scale itself is correct. This is published as a limitation in the
object README, not silently compensated.

## Phase 2 deliverables

| Item | State |
|---|---|
| Format verified against real exports | ✅ |
| Pose convention (no axis flip) | ✅ `resolve_pose_convention.py` |
| Depth scale verified without a physical reference | ✅ `verify_metric_scale.py` |
| Capture QC incl. subject distance/confidence | ✅ `inspect_capture.py` |
| Object isolation + robust measurement | ✅ `crop_object.py`, `measure_object.py` |
| First real object reconstructed **and measured** | ✅ dumbbell, −4.4 % |
| Packaging with schema validation + checksums | ✅ `package_dataset.py` |
| Published bundle | ✅ `dataset/dumbbell_spinlock_01` (770 files, 835 MB, checksums verified) |

## Publication hardening (2026-07-22)

Two fixes in `package_dataset.py`, so they apply to **every** future bundle.

### 1. No local paths in published files

`provenance.json` used to carry `source_raw_dir` / `source_processed_dir`
verbatim — i.e. `/mnt/c/Users/<user>/Downloads/...` and `/home/<user>/...`,
handing every downloader the packager's username and directory layout. It now
records only `capture_id` (the capture folder's basename).

A **leak guard** (`find_path_leaks`) scans every `.json`/`.md`/`.csv` in the
finished bundle and *refuses to publish* if a local path appears. It is
unit-tested by `scripts/test_leak_guard.py`, which plants each path form and
checks it is caught:

```bash
python scripts/test_leak_guard.py     # 11 cases, all pass
```

That test immediately earned its keep: the first version of the guard **missed
native Windows paths inside JSON**, because JSON escapes `C:\Users` to
`C:\\Users`. Both forms — plus `/home/`, `/mnt/`, `/Users/` and
`\\wsl.localhost\` UNC — are now covered.

### 2. Colour frames ship as JPEG

The colour frames are decoded from Stray's H.264 `rgb.mp4`, so they are
**already lossy**; storing them as PNG spent ~3.7 MB/frame losslessly preserving
compression artefacts. Colour now defaults to JPEG q92 with **4:4:4 chroma**
(no chroma subsampling — chroma resolution matters for colour-based CV work).

| | before | after |
|---|---|---|
| colour | 695 MB (PNG) | **153 MB** (JPEG q92) |
| depth + confidence | 7.1 MB | 7.1 MB (unchanged) |
| **bundle total** | **798 MB** | **256 MB** |

Measured fidelity vs the PNG source: **PSNR 44–46 dB**, mean absolute error
~1/255, worst-case pixel 14/255. Visually lossless.

> **Depth and confidence are never re-encoded.** Depth is uint16 metric
> millimetres and confidence is the categorical set `{0,1,2}`; a lossy codec
> would silently turn both into wrong numbers. Verified bit-identical to source
> after packaging. `--color-format png` restores fully lossless colour if a
> consumer ever needs it.

## Object 2 — `creatine_tub_01` (capture `2994431dc4`, 2026-07-22)

Cleanest capture so far: QC exit 0 with **no warnings**, subject at 0.425 m,
86 % high-confidence, orbit radius 0.444 m giving **radius ÷ distance = 0.70**
(exactly the target), 360° azimuth. 1796 frames → 257 at stride 7.

**Metric gate: PASS at −0.9 %** (mesh 14.9 cm vs 15.0 cm measured, long axis).

### This resolves the dumbbell's −4.4 %

Two objects now measured through the identical pipeline:

| object | surface | error |
|---|---|---|
| `dumbbell_spinlock_01` | chrome bar, dark glossy end caps | **−4.4 %** |
| `creatine_tub_01` | matte HDPE plastic | **−0.9 %** |

A systematic scale error would bias both equally. It does not — the matte object
lands within 1 %. That confirms the dumbbell's deficit was **material-specific
dropout at the specular chrome tips**, exactly as hypothesised, and not a scale
problem in the pipeline. Combined with `verify_metric_scale.py` finding its
minimum at 1.00, metric scale is now well established.

**Practical consequence:** expect ~1 % accuracy on matte, opaque objects and a
few percent short on specular or dark-tipped ones. Worth stating per object.

Surface coverage around the long axis was checked at **360/360°** for both
objects — no unseen sides.

## Datasheet (2026-07-22)

`dataset/DATASHEET.md`, per Gebru et al. (2021), generated by
`scripts/make_datasheet.py`. Facts vs judgement are kept strictly apart:

* **Computed from the bundles:** object inventory, category/material,
  per-object frame counts and sizes, capture-conditions table, colour/depth
  encodings, resolutions, and the metric-accuracy table with its error range.
  Nothing factual is typed by hand, so the document cannot drift as objects are
  added — re-run after each one.
* **Hand-written in `datasheet_answers.toml`:** motivation, sampling rationale,
  intended and inappropriate uses, fairness caveats, distribution, maintenance.

Unanswered questions carry a `TODO:` prefix, render as **UNANSWERED** in the
output, are listed on stderr, and make the script exit non-zero — an incomplete
datasheet cannot pass for a finished one. Currently **9 open**, all requiring
Micke's input: release version, iPhone model, creator, funding, capture
timeframe, hosting/DOI, maintainer contact, update policy, issue reporting.

Drafted from what the pipeline actually did (and therefore worth reviewing
rather than accepting): the sampling strategy is described honestly as a
convenience sample; the "should not be used for" section rules out treating the
supplied meshes as ground truth and rules out category-level generalisation
claims; the fairness caveat names the single-household, single-operator,
single-device limitation.

## Measurement estimator bug (2026-07-22) — found by the air purifier

`measure_object.py` restricted points to a **fixed 3 cm** radius from the fitted
axis before measuring the span. That silently works for a thin rod (the dumbbell
bar) but collapses on anything bulkier: the air purifier's surface sits ~8 cm
from its axis, so the cutoff kept 391 stray interior points and reported the
object as **0.4 cm long** — a −98.8 % gate failure caused entirely by the tool.

The cutoff is now derived from the object's own radial spread (default: the
97.5th percentile of radial distance), which handles a thin bar and a wide
cylinder alike. A sweep confirms the result barely depends on the choice:

| object | p90 | p95 | p97.5 | p99 | p100 |
|---|---|---|---|---|---|
| dumbbell | 53.1 | 53.1 | 53.1 | 53.1 | 53.1 |
| tub | 15.2 | 15.2 | 15.2 | 15.3 | 15.3 |
| purifier | 34.3 | 34.3 | 34.3 | 34.3 | 34.3 |

**All previously reported measurements were re-run**, and two moved: the
dumbbell 53.4 → 53.1 cm (−4.4 % → −5.0 %) and the tub 14.9 → 15.2 cm
(−0.7 % → +1.3 %). Both bundles were repackaged so `metadata.json` matches the
current estimator.

### A claim this retracted

With two objects it looked like accuracy was cleanly material-dependent — matte
within ~1 %, specular a few percent short — and that sentence was written into
the datasheet generator. The **matte** air purifier then measured −3.4 %,
contradicting it. The generated prose is now data-driven: it reports the signed
range, how many objects read short, and states explicitly that the dependence on
material is *suggestive rather than established* at this sample size. A neat
story from two data points was not worth publishing.

## Dataset assembled (2026-07-22)

**3 objects, 757 frames, 840 MB**, all metric-gated and checksum-verified.

| Object | Category | Frames | Metric error |
|---|---|---|---|
| `dumbbell_spinlock_01` | dumbbell | 253 | −5.0 % |
| `creatine_tub_01` | supplement container | 257 | +3.3 % |
| `air_purifier_01` | air purifier | 247 | −2.2 % |

### Five captured, two excluded — and the datasheet says so

| Excluded | Why it failed |
|---|---|
| Clorox spray bottle | Glossy plastic over translucent liquid on a glossy hardwood floor. Fused to a featureless blob; trigger handle lost entirely. |
| Paperback book | Thin, flat, sharp-edged, dark cover. Depth smoothing rounded the edges away — reconstructed as 13.4 × 12.9 × 4.3 cm, nothing like a paperback. |

Neither was a capture error: both passed screening with full 360° coverage and
high depth confidence. They failed on **object properties** — specularity and
translucency in one case, thin flat geometry in the other.

This is selection bias and it is disclosed in the datasheet, in both
`sampling_strategy` and `harms`: the published objects are the subset this
sensor handles well (chunky, matte, opaque, curved), so any benchmark result on
this set should be read as an **optimistic bound**, not a typical case. Omitting
that would have made the method look more reliable than it is.

### A second measurement caveat now recorded

Separating an object from its support surface is not unique — changing how
aggressively the support plane is removed shifts the measured dimension by
roughly 1–2 %. The metric table therefore carries methodological uncertainty of
that order on top of sensor error, and the datasheet says so explicitly.

## Consumer-side validation (`verify_bundle.py`)

Every other check in this project validates the data using the pipeline that
produced it, which structurally cannot catch the worst dataset bug: **the
documentation disagreeing with the data.** A downloader has no access to our
code — only the files and the README.

`scripts/verify_bundle.py` therefore imports **nothing** from the pipeline (no
`stray_format`, no shared constants) and reimplements loading from scratch,
following only what the bundle's own README and `cameras.json` claim.

```bash
python scripts/verify_bundle.py dataset/<object_id>
```

The decisive check is geometric: two frames from **opposite sides of the orbit**
are unprojected into world coordinates using only the documented convention
(uint16 mm depth, OpenCV camera axes, `camera_to_world` as published). If the
documentation is correct they land on the same physical surface. If a consumer
would have to guess — a transposed matrix, a flipped axis, metres mislabelled as
millimetres — the clouds separate and the check fails.

It also verifies frame-count agreement across all four streams, filename
correspondence, the documented dtypes and confidence value set, that
`world_to_camera` really is the inverse of `camera_to_world`, that the pose
rotation is orthonormal and right-handed, plausible metric depth, full licence
text, absence of TODO placeholders and local paths, and every checksum.

**All three published bundles pass**, with cross-orbit centroid separations of
0.03–0.32 × scene size:

| Bundle | Result |
|---|---|
| `air_purifier_01` | pass — 749 checksums, all documented claims hold |
| `creatine_tub_01` | pass |
| `dumbbell_spinlock_01` | pass |

Run this on every bundle before upload. It is the last gate.

## Reproducibility bug: the measurement was not deterministic (2026-07-22)

Running `crop_object.py` twice on the **same** object with the **same** arguments
returned different sizes. On the small dark case it alternated bimodally between
**15.4 and 17.6 cm — a 14 % swing, wider than the ±5 % gate those numbers feed.**

| object | 6 identical runs (before) |
|---|---|
| black case | 17.6, 15.6, 15.4, 17.6, 15.5, 15.4 |
| supplement tub | 16.1, 15.8, 15.9, 15.7, 15.8, 15.8 |
| air purifier | 35.4 ×6 (stable) |

Cause: Open3D's `segment_plane` is RANSAC, and **version 0.19 exposes no seed
parameter**, so the support-plane fit differed every run. Large clean objects
were unaffected; small or sparse ones flipped between solutions.

Fix: RANSAC was the wrong tool. The world frame is gravity-aligned (+Y up), so
the support surface is horizontal. `crop_object.py` now locates it as the
densest band of outer-ring points along Y and least-squares fits a plane to that
band — allowing slight tilt, using no randomness at all. Verified: **5 identical
runs now return identical values for every object.**

A measurement that changes when you rerun the same command is not a
measurement; this would have quietly undermined every metric-check number in
the datasheet.

## Preview renders were washing out dark objects

`preview.png` **ships inside every published bundle**, so this was a defect in
the released data, not just a local annoyance. Filament's post-processing
(tone mapping / bloom) brightened an unlit point cloud enough to render a black
case as pale cream — misleading enough that it twice made me think object
isolation had failed when it had not. Post-processing is now disabled for these
renders, and dark objects render dark.

## Next (Phase 3)

1. Capture 2–3 more objects (matte, ≥15 cm, 0.35–0.5 m) and package each.
2. Fill `templates/DATASHEET_TEMPLATE.md` once the set exists — it is a
   per-*dataset* document, not per-object.
3. Decide hosting + DOI, then publish.
4. Optional: Nerfstudio/splatfacto (`docs/NERFSTUDIO_SPLATFACTO.md`).

## Metric-scale gate (`measure_object.py`)

Mesh measurement of the dumbbell bar, endpoint to endpoint:

| Method | Span |
|---|---|
| Raw (all points) | **53.8 cm** |
| After statistical outlier removal (672 pts dropped) | **53.8 cm** |
| Outlier-removed, 0.5–99.5 percentile | 52.4 cm |
| Outlier-removed, 1–99 percentile | 51.2 cm |

Headline: **53.8 cm**. Raw and outlier-removed agree exactly, so the span is not
being set by floaters. The percentile trims cut into the genuine bar tips (few
points there) and understate it, so they are reported for transparency but are
not the answer. Endpoints are rendered as markers in
`renders/object02_measurement.png` for audit — the marker sits on the bar tip.

Run the gate with: `python scripts/measure_object.py --name object02 --tape-cm <N>`
(pass = within ±5 %).

### Two measurement traps found and fixed

1. **Crop clipping.** The original 0.30 m crop radius (0.60 m box) was barely
   larger than the object. Sweeping the radius shows the span only stabilises at
   ≥0.35 m: `0.25→18.1, 0.30→18.1, 0.35→53.6, 0.40→53.8, 0.45→53.8 cm`.
2. **Cluster selection picked scraps.** `crop_object.py` chose the cluster
   *nearest* the object centre, so a 427-point fragment once beat the
   15,000-point dumbbell, making the measurement swing with crop radius. Now a
   cluster must hold ≥25 % of the largest cluster's points before proximity is
   considered (`--min-cluster-frac`).

## Confidence filtering — investigated, NOT the cause of ragged edges

The shipped fusion already used `--min-confidence 2`, and **2 is the maximum**
(ARKit emits only 0/1/2), so there is no higher setting to try. Measured:

| min-confidence | fused points | disconnected clusters | object result |
|---|---|---|---|
| 0 | 1,032,340 | 234 | — |
| 1 | 880,993 | 192 | degrades: 20.0 cm fragment, 11.9 cm off-centre |
| **2** | 758,534 | **90** | **full 53.8 cm bar, 32k pts, 3.3 cm off-centre** |

Level 2 is both the ceiling and empirically the best on every axis. **The ragged
boundaries and floaters are therefore not a confidence-tuning issue** — they are
inherent to single-view-corroborated surfaces at the edge of the capture volume.
What does help downstream is statistical outlier removal plus the object crop,
both of which `crop_object.py` / `measure_object.py` apply.

## Documented quality defects (published in every object README)

- **Rounded/bloated high-curvature edges.** ARKit `sceneDepth` is a smoothed,
  inpainted 256×192 map; at 0.5 m one depth pixel spans ≈2.6 mm and the
  smoothing covers several pixels, blunting rims by roughly **0.5–1 cm**. The
  weight plates read thicker and rounder than they are.
- **Torn boundaries + floating fragments** at the capture-volume edge (~90
  disconnected clusters in the fused scene).
- **Specular/dark surfaces** (the chrome bar) give dropout and noise.
- **Depth is 7.5× coarser than RGB**; fine detail lives in the colour, not geometry.
- `fusion/*.ply` is a **quality-assessment reconstruction, not ground truth**.

## Next

1. Tape-measure the bar; run the gate. If within ±5 %, Phase 2 closes.
2. Re-package with `--metric-mesh-cm/--metric-tape-cm` so the check is recorded
   in `metadata.json` and the published README.
3. Capture 2–3 more objects (matte, ≥15 cm, 0.35–0.5 m) and package.
4. Optional: Nerfstudio/splatfacto (`docs/NERFSTUDIO_SPLATFACTO.md`).
