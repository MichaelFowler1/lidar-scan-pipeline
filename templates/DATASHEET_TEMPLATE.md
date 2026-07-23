# Datasheet — {DATASET_NAME}

Following *Datasheets for Datasets* (Gebru et al., 2021). Fill every section
before publishing; delete none of the headings so consumers know what was
considered. "N/A" is an acceptable answer.

## Motivation

- **For what purpose was the dataset created?** (task, gap it fills)
- **Who created it and on whose behalf?**
- **Who funded its creation?**

## Composition

- **What do instances represent?** (one 360° RGB-D scan of a single physical object)
- **How many instances are there?** (objects, total frames)
- **Category / material distribution.**
- **What data does each instance include?** RGB frames, LiDAR depth (mm),
  confidence maps, per-frame 6-DoF poses, IMU, intrinsics, metadata.
- **Is anything missing from individual instances?** (e.g. dropped frames,
  low-confidence regions, occluded undersides)
- **Are there recommended data splits?**
- **Any errors, noise, redundancies?** (LiDAR range/quantization limits;
  synthetic vs real; pose drift on long orbits)
- **Does it rely on external resources?**

## Collection process

- **How was the data acquired?** (Stray Scanner on iPhone {MODEL}; handheld/turntable)
- **Sampling strategy.** (which objects, why)
- **Over what timeframe was it collected?**
- **Were people involved?** (only the operator; no human subjects captured)
- **Ethical review?** (N/A if no human/PII data)

## Preprocessing / cleaning / labeling

- **What preprocessing was done?** (Stray export → `stray_convert.py`
  normalization: ARKit→OpenCV pose conversion, intrinsic rescaling, confidence
  passthrough; TSDF fusion for QC only)
- **Was raw data saved?** (yes — `raw/`, kept out of the published bundle)
- **Is the software available?** (yes — `scripts/`, pinned in `requirements.lock.txt`)

## Uses

- **What has the dataset been used for so far?**
- **What (else) could it be used for?** (novel-view synthesis, 6-DoF pose est.,
  category-level reconstruction, Gaussian Splatting)
- **Anything that should NOT be done with it?**
- **Known limitations that could cause harm/unfairness?**

## Distribution

- **How is it distributed?** (host, DOI/URL)
- **License:** CC-BY-4.0.
- **Any IP / third-party restrictions on the captured objects?**
- **Export controls / regulatory restrictions?** (N/A expected)

## Maintenance

- **Who maintains it and how are they contacted?**
- **Will it be updated? How often, and how announced?**
- **Versioning scheme.** (dataset version + `internal_format_version`)
- **How can others contribute or report issues?**
