# Datasheet — iPhone LiDAR 360° Object Scans (pilot)

Following *Datasheets for Datasets* (Gebru et al., 2021).

**Version:** 0.2.0 ·
**Objects:** 5 · **Frames:** 1,359 · **Total size:** 1.40 GB ·
**Licence:** CC-BY-4.0 · **Generated:** 2026-07-24

> The factual sections of this document are generated directly from the packaged
> bundles by `scripts/make_datasheet.py`. Re-run it whenever an object is added
> so the counts cannot drift.

---

## Motivation

**For what purpose was the dataset created?**

This is a PILOT release. It provides a small number of everyday physical objects captured as posed RGB-D sequences with unmodified consumer hardware, together with an unusually complete account of how the capture behaves and where it fails.

Most object-scan datasets are captured with rigs, turntables or studio setups. This one is handheld, in ordinary domestic rooms, on a phone anyone owns, so that methods can be exercised against the noise, dropout and smoothing that real consumer capture produces rather than against clean studio geometry.

The deliberate emphasis is on verification rather than volume. Every object's reconstruction has been checked against a physical measurement of one rigid dimension; the metric scale of the depth has been confirmed independently of any physical reference; the pose convention was established empirically rather than assumed; and the objects that failed to reconstruct are documented rather than quietly dropped. At four objects the documentation is the contribution, not the data volume.

**Who created it and on whose behalf?**

Created by an independent researcher working on personal time, not on behalf of any organisation.

**Who funded its creation?**

No external funding. Created independently using equipment already owned.

---

## Composition

**What do instances represent?**

Each instance is one physical object, captured as a 360° handheld orbit and
delivered as a sequence of posed RGB-D frames. One object per bundle directory.

**How many instances are there?**

5 objects, 1,359 frames in total, 1.40 GB on disk.

| Object | Category | Material | Frames | Size (cm) | Metric error | Bundle |
|---|---|---|---|---|---|---|
| `air_purifier_01` | air_purifier | matte white ABS/polypropylene housing with a perforated intake grille | 247 | 17.6 × 17.6 × 35.5 | -3.4 % | 284 MB |
| `creatine_tub_01` | supplement_container | HDPE plastic tub with black polypropylene screw lid, matte body | 257 | 10.9 × 10.9 × 15 | +2.7 % | 290 MB |
| `dumbbell_spinlock_01` | dumbbell | chrome-plated steel bar with cast-iron plates | 253 | 53.1 × 19 × 19 | -5.0 % | 266 MB |
| `glasses_case_01` | glasses_case | black semi-rigid moulded case | 262 | 17.8 × 6.3 × 3.6 | -3.8 % | 236 MB |
| `xbox_controller_01` | game_controller | matte white plastic housing with textured grip panels | 340 | 15.2 × 10.7 × 3.7 | +3.0 % | 325 MB |

Materials are deliberately varied rather than uniformly easy. The set spans
matte plastic, painted metal, dark IR-absorbing moulded plastic, and one
**specular** object — the chrome-plated dumbbell bar — which is the hardest case
included and carries the largest metric deviation. That object is retained
precisely because it shows the failure mode: chrome returns no depth, so the
reconstruction stops short of the true edge. Sizes span 15–53 cm on their longest axis.

**What does each instance contain?**

| Component | Detail |
|---|---|
| Colour frames | 1920×1440 RGB — JPEG quality 92, 4:4:4 — source frames were decoded from H.264 and already lossy |
| Depth maps | 256×192, **uint16 millimetres**, lossless PNG; `0` = no return |
| Confidence maps | 256×192, uint8 `{0,1,2}` = low/medium/high (ARKit), lossless PNG |
| Camera poses | per frame, 4×4 `camera_to_world`, OpenCV axes, metric world |
| Intrinsics | **per frame** — autofocus shifts focal length within a capture |
| IMU | accelerometer (in *g*) and rotation rate |
| Geometry | TSDF mesh, point cloud, and the object isolated from its support |
| Metadata | schema-validated attributes, capture conditions, provenance, checksums |

Depth and confidence are never lossily compressed: they carry metric and
categorical values that a lossy codec would silently corrupt. Only colour is
re-encoded, and only because the source frames were decoded from an H.264 video
and were already lossy.

**Is anything missing from individual instances?**

Yes, and predictably so. Object undersides are never captured — every object
rests on a surface. Specular, transparent and very dark regions return little or
no depth; the affected areas are marked in each object's confidence maps and
noted in its README. Reconstructions stop slightly short at specular edges.
Where a source video frame count differed from the pose count by one, the
sequence was truncated to the shorter of the two.

**Are there recommended data splits?**

No train/validation/test split is defined, and at this size none would be meaningful. Any split should be chosen to suit the task; objects should not be divided across folds if per-object generalisation is being measured.

**Any errors, noise, or redundancies?**

ARKit's `sceneDepth` is a smoothed, inpainted 256×192 map. At a ~0.5 m working
distance one depth pixel spans roughly 2.6 mm and the smoothing extends over
several pixels, so sharp rims are blunted by about 0.5–1 cm and small
high-curvature features read thicker than they are. Fused scenes contain torn
boundaries and floating fragments where a surface was seen by only one or two
views; the supplied `object_cropped.ply` is the object with its support surface
removed and is the cleaner starting point. Frames were subsampled from ~60 fps
capture, so consecutive frames remain highly correlated.

**Does it rely on external resources?**

The release is self-contained. It does not link to or depend on any external resource, and every file needed to use it is inside the bundles. The capture software (Stray Scanner, iOS) and the processing pipeline are named for reproducibility but are not required to consume the data.

---

## Collection process

**How was the data acquired?**

Captured with the Stray Scanner iOS app on iPhone 13 Pro (LiDAR), Stray Scanner app, handheld. The
object is placed on a surface and left stationary while the operator walks the
phone around it in a single 360° orbit at roughly 0.35–0.5 m. This matters: the
poses come from ARKit's visual-inertial odometry, which assumes a static scene.
Rotating an object in front of a stationary phone produces poses that cannot
reconstruct it, and captures are screened for this before processing.

Each capture is checked before it is used. The screening measures the orbit
radius relative to the working distance, the azimuth coverage, the distance to
the nearest subject and the confidence of the depth returned from it. Captures
that fail are re-shot rather than salvaged.

**Working range.** Captures were shot at 0.4–0.75 m. Two limits bound this from
both sides. Below about **0.25 m** ARKit's LiDAR becomes unreliable and a small
object smooths into whatever it is resting on. At the other end, ARKit's
`sceneDepth` is a smoothed, inpainted 256×192 map whose edge blur is roughly
constant in absolute terms (~0.5–1 cm at these distances), so the *relative*
error grows as objects shrink. Measured against physical dimensions, objects of
15 cm and above land inside ±5 %, while a 9 cm object came out **+17.8 %** and
was excluded. Treat **~15 cm as a practical lower bound** on object size for
this sensor at this working distance.

**Sampling strategy**

Objects were chosen opportunistically from household items, subject to the constraints the sensor imposes. This is a convenience sample, not a representative one.

The published objects are also a SELECTED sample, and this materially affects how the set should be read. Ten objects were captured and five were excluded after processing, so half of everything attempted did not make it in.

Four of the five failed on object properties rather than technique. All four passed capture screening with full 360 degree azimuth coverage and high depth confidence:

* a trigger spray bottle, glossy plastic over translucent liquid on a glossy hardwood floor. Fused into a featureless blob with the trigger handle lost. * a paperback book, thin and flat with sharp edges and a dark cover. Depth smoothing rounded the edges away, and the reconstructed proportions (13.4 x 12.9 x 4.3 cm) bore little relation to a paperback's true shape. * a small white container, roughly 9 cm on its longest axis. Reconstructed at 10.6 cm, an error of +17.8 %, failing the +/-5 % gate. * a small cardboard carton, 12.7 cm on its longest side. Chunky enough to survive as a recognisable object, but every corner and edge was rounded off by depth smoothing, and it measured 13.5 cm for an error of +6.1 %.

The fifth was a capture-geometry failure and is worth separating out. A dark ceramic mug was orbited too steeply, at a mean camera elevation of 49 degrees and up to 87 degrees, close to straight down. Its vertical walls were only ever seen at a grazing angle, so they returned poor depth and the reconstructed height came out at 6.9 cm against a true 11.4 cm. That one is a technique error, not a statement about mugs, and orbiting nearer the object's own height would likely fix it.

Read the published objects as the subset this sensor handles well, meaning chunky, opaque, larger than roughly 15 cm and without sharp corners, and not as evidence that the method works on arbitrary household objects.

| Object | Lighting | Background | Capture |
|---|---|---|---|
| `air_purifier_01` | indoor daylight, warm interior light | patterned green and red wool rug, hardwood floor edge | handheld 360 orbit at ~0.73 m, single pass |
| `creatine_tub_01` | indoor daylight, warm interior light | patterned green and red wool rug, hardwood floor edge | handheld 360 orbit at ~0.43 m, single pass |
| `dumbbell_spinlock_01` | indoor, warm ceiling light, evening | patterned red wool rug, hardwood floor edge | handheld 360 orbit at ~0.5 m, single pass |
| `glasses_case_01` | indoor daylight from a window, warm interior light | oak hardwood floor | handheld 360 orbit at ~0.51 m, single pass |
| `xbox_controller_01` | indoor daylight, warm interior light | patterned red wool rug, hardwood floor edge | handheld 360 orbit at ~0.48 m, single pass |

**Over what timeframe was it collected?**

All captures were recorded over two days, 21-22 July 2026. Dates come from the original Stray Scanner exports. The odometry timestamps inside each bundle are device uptime, not wall-clock time, and cannot be used to recover the capture date.

**Were any people involved?**

No people are the subject of any capture. The operator's hand or fingers appear incidentally at the edge of a few frames while positioning the phone. Rooms are domestic interiors belonging to the creator; no other individuals, faces, screens or documents are visible.

**Was there ethical review?**

Not applicable. The release contains no human subjects, no personally identifying information, and no data about people. No review board approval was sought or required.

---

## Preprocessing / cleaning / labelling

Raw Stray Scanner exports are normalised into the published layout: the H.264
colour video is decoded to individual frames, per-frame poses and intrinsics are
parsed from the odometry record, and depth intrinsics are derived by rescaling
the colour intrinsics to the depth resolution — the two sensors share an optical
axis, so registration is a pure rescale. Poses are published as `camera_to_world`
in OpenCV camera axes. Frames are subsampled by a fixed stride, recorded per
object in `provenance.json`.

TSDF fusion is run for quality assessment and to produce the supplied geometry.
It is not used to alter the frames, depth or poses in any way.

**Was the raw data retained?**

Yes. The original Stray Scanner exports are kept by the creator and are not part
of the published bundles, which contain the normalised data only.

**Is the processing software available?**

Yes — the full pipeline, including the capture screening and the measurement
tooling, with pinned dependency versions. Each bundle records the pipeline
version and settings that produced it in `provenance.json`.

---

## Metric accuracy

| Object | Dimension | Reconstruction | Measured | Error |
|---|---|---|---|---|
| `air_purifier_01` | height, base to top rim (hand measurement) | 34.3 cm | 35.5 cm | -3.4 % |
| `creatine_tub_01` | long axis, base to top of lid (hand measurement) | 15.4 cm | 15.0 cm | +2.7 % |
| `dumbbell_spinlock_01` | bar length, end cap to end cap (hand measurement) | 53.1 cm | 55.9 cm | -5.0 % |
| `glasses_case_01` | long axis (hand measurement) | 17.1 cm | 17.8 cm | -3.8 % |
| `xbox_controller_01` | overall length (hand measurement) | 15.7 cm | 15.2 cm | +3.0 % |

Every object is checked against a physical measurement of one rigid dimension. Signed error spans -5.0 % to +3.0 % (mean absolute 3.6 %), and 3 of 5 objects reconstruct **short** of the measured size. The largest deviation is `dumbbell_spinlock_01` at -5.0 %, whose measured dimension terminates in specular chrome that returns no depth. Treat these as the observed spread on a handful of objects, not as a calibrated offset to correct for: the error is not constant, and with this few objects its dependence on material and geometry is suggestive rather than established. Hand measurements were taken with a LiDAR-based phone app, which shares a sensing modality with the capture itself and so is not a fully independent reference.

Depth scale was additionally verified without any physical reference: holding
the camera trajectory at its true metric scale and sweeping a multiplier over
the depth values, cross-view agreement is minimised at a multiplier of exactly
1.00, confirming the millimetre interpretation is correct.

One further caveat on the numbers above. Measuring a reconstructed object first
requires separating it from the surface it stands on, and that separation is not
unique: changing how aggressively the support plane is removed shifts the
measured dimension by roughly 1–2 %. The figures in the table therefore carry
methodological uncertainty of that order **on top of** the sensor's own error.
They are reported to one decimal place because that is the precision of the
arithmetic, not because the underlying measurement is that repeatable.

---

## Uses

**What has the dataset been used for so far?**

The set has not been used in any published work. It was produced alongside, and used to validate, the capture and processing pipeline that generated it, and it accompanies a technical writeup describing what that process revealed.

**What else could it be used for?**

The realistic uses at this size are all per-scene rather than data-driven:

* PER-SCENE RECONSTRUCTION AND NOVEL-VIEW SYNTHESIS. Methods that fit each scene independently — TSDF fusion, neural surface reconstruction, NeRF, Gaussian Splatting — treat each object as a complete, self-contained test scene with known poses and verified metric scale. Four objects means four valid scenes, not an inadequate sample.

* LOADER AND PIPELINE VALIDATION. The conventions here were established empirically and are documented precisely, and each bundle has been verified to be loadable from its own documentation alone. That makes the set useful as a correctness check for RGB-D ingest code, where a silently transposed matrix or a flipped axis is easy to ship and hard to notice.

* DEPTH SUPER-RESOLUTION AND COMPLETION RESEARCH. Each frame pairs a 1920x1440 colour image with a 256x192 depth map from the same instant and optical axis, plus a per-pixel confidence map. That is a directly usable input/target pairing for guided depth upsampling and completion, and the smoothing and dropout characteristics are documented.

**Is there anything it should not be used for?**

THIS IS NOT A TRAINING SET. Four objects and roughly one thousand frames is orders of magnitude short of what any feed-forward or data-driven model requires, and no amount of documentation changes that. Do not use it to train models, and do not report benchmark numbers computed on it as though they generalise.

Do not treat the supplied meshes or point clouds as ground-truth geometry. They are TSDF reconstructions derived from the same depth data, produced for quality assessment, and they inherit every error the depth has. Work needing metrology-grade accuracy, sub-centimetre surface detail, or reliable geometry on specular or transparent surfaces needs a different capture method.

The set cannot support category-level claims: it contains four unrelated categories with a single instance each.

**Are there limitations that could cause harm or unfairness?**

The objects are inanimate household items and the risk of direct harm is low. The meaningful caveats are representational.

First, this is a convenience sample from one household, one operator, one device and a small number of lighting conditions. Methods tuned on it may not transfer, and it cannot support claims about performance "in the wild".

Second, and easier to miss: the objects were selected for reconstructing well. Five of ten captured objects were dropped, so half of everything attempted was discarded. Any accuracy figure computed on this set is therefore an optimistic bound, not a typical case, and should be reported as such.

---

## Distribution

**How is it distributed?**

> **UNANSWERED —** paste the v0.2.0 version DOI below once the new Zenodo version draft exists. The concept DOI never changes, but each release mints its own version DOI, and a datasheet must not claim one that does not resolve. Zenodo reserves the DOI on the draft before publishing, so fill it in and regenerate before going public.
>
> Distributed through two channels. Zenodo holds the archival, citable record and mints the DOI that should be used in citations. Hugging Face Datasets carries a mirror for discoverability and convenient loading. Both hold identical content; if they ever disagree, Zenodo is authoritative.
>
> Each object is published as its own self-contained archive rather than one combined download, so a consumer can take only the objects they need. Every bundle carries its own README, LICENSE and SHA256SUMS and is usable in isolation. This datasheet and the accompanying writeup apply to the release as a whole.
>
> Zenodo mints two identifiers. The CONCEPT DOI always resolves to the most recent version and is the one to cite when referring to the dataset in general. The VERSION DOI names one specific release, and is the one to cite for exact reproducibility.
>
> Concept DOI (all versions): 10.5281/zenodo.21499802 Version DOI (v0.2.0): <reserve on the new-version draft> Version DOI (v0.1.0 pilot): 10.5281/zenodo.21499803 Hugging Face mirror: not yet created
>
> Cite this dataset as:
>
> Fowler, Michael (2026). iPhone LiDAR 360° RGB-D Object Scans (pilot) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21499802
>
> To cite this pilot release specifically, substitute the version DOI https://doi.org/10.5281/zenodo.21499803

**Licence**

CC-BY-4.0. The full licence text ships in every object bundle. Attribution
lines are recorded per object in its README.

**Third-party rights over the captured objects**

The captured objects are mass-produced consumer goods photographed in a private home. Brand names and product labelling are visible on some objects. These are incidental to the geometry and are not licensed by their respective owners; the CC-BY-4.0 licence covers the capture, not any trademark visible within it. The presence of a brand is not endorsement.

**Export controls or regulatory restrictions**

None. No export-controlled or regulated content is present.

---

## Maintenance

**Who maintains it, and how are they contacted?**

Maintained by the creator, Michael Fowler, independently and with no institutional affiliation. Contact: fm66254@umbc.edu — this address is provided for correspondence only and does not indicate institutional affiliation, sponsorship or endorsement.

**Will it be updated?**

Yes. This is still an early pilot and the intended growth path is to roughly 10-15 objects, with 2-3 instances per category rather than more one-off categories. Multiple instances of a category are what would make intra-category comparison possible; more unrelated singletons would not.

Additions will be published as new versioned releases rather than by modifying files in place, so an existing download stays reproducible. The release version and each bundle's internal_format_version together identify what a given copy contains.

**Versioning**

The release carries its own version, beginning at 0.1.0 to signal pilot status. Independently, every object bundle records `internal_format_version` in its provenance.json, which changes only when the on-disk layout changes. Consumers should check that field rather than inferring layout from the release version.

**How can others contribute or report problems?**

Report problems, errors or questions by email to fm66254@umbc.edu. Corrections to object metadata and reports of reconstruction errors are both welcome.

**Integrity**

Every bundle ships a `SHA256SUMS` manifest covering all of its files. Verify
with `sha256sum -c SHA256SUMS` from inside an object directory.
