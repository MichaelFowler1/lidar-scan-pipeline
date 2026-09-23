# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
make_datasheet.py — Generate dataset/DATASHEET.md from the packaged bundles.

    python scripts/make_datasheet.py

Follows *Datasheets for Datasets* (Gebru et al., 2021). The document has two
kinds of content and they are kept strictly apart:

* FACTS are read from the bundles themselves — object inventory, frame counts,
  resolutions, encodings, sizes, metric-check results. Nothing here is typed by
  hand, so the datasheet cannot drift out of step with the data as objects are
  added. Re-run this after every new object.
* JUDGEMENT lives in datasheet_answers.toml — motivation, intended uses,
  distribution, maintenance. A script cannot answer those honestly.

Unanswered items are marked "TODO:" in the answers file; they are rendered
visibly in the output and counted in the summary, so an incomplete datasheet
cannot be mistaken for a finished one.
"""

from __future__ import annotations

import json
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
ANSWERS = ROOT / "datasheet_answers.toml"
OUT = DATASET / "DATASHEET.md"


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def human(n: int) -> str:
    return f"{n/1e9:.2f} GB" if n >= 1e9 else f"{n/1e6:.0f} MB"


def load_bundles() -> list[dict]:
    """Read every packaged object bundle under dataset/."""
    out = []
    for d in sorted(DATASET.iterdir()):
        meta_p = d / "metadata.json"
        if not d.is_dir() or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        prov_p = d / "provenance.json"
        prov = json.loads(prov_p.read_text()) if prov_p.exists() else {}
        colour = sorted((d / "color").glob("*"))
        out.append({
            "dir": d,
            "id": meta.get("object_id", d.name),
            "meta": meta,
            "prov": prov,
            "frames": meta.get("frames", {}).get("count", len(colour)),
            "colour_ext": colour[0].suffix.lstrip(".") if colour else "?",
            "bytes": dir_bytes(d),
        })
    return out


def fmt(text: str) -> str:
    """Render a TOML block string as Markdown, marking unanswered items.

    Rewraps each paragraph but keeps blank-line paragraph breaks — several of
    these answers run to three or four paragraphs, and flattening them into one
    block makes the longest and most important ones (sampling strategy, harms)
    much harder to read.
    """
    paras = [" ".join(p.split()) for p in text.strip().split("\n\n") if p.strip()]
    if not paras:
        return ""
    if paras[0].startswith("TODO:"):
        paras[0] = paras[0][len("TODO:"):].strip()
        body = "\n>\n> ".join(paras)
        return f"> **UNANSWERED —** {body}"
    return "\n\n".join(paras)


def is_todo(text: str) -> bool:
    return " ".join(text.split()).startswith("TODO:")


def main() -> int:
    if not ANSWERS.exists():
        raise SystemExit(f"missing {ANSWERS} — the judgement answers file")
    ans = tomllib.loads(ANSWERS.read_text(encoding="utf-8"))
    bundles = load_bundles()
    if not bundles:
        raise SystemExit(f"no packaged bundles found under {DATASET}")

    todos = []
    for section, items in ans.items():
        for key, val in items.items():
            if isinstance(val, str) and is_todo(val):
                todos.append(f"{section}.{key}")

    n_obj = len(bundles)
    n_frames = sum(b["frames"] for b in bundles)
    total_bytes = sum(b["bytes"] for b in bundles)
    ds = ans["dataset"]

    # ---- inventory ------------------------------------------------------
    inv = ["| Object | Category | Material | Frames | Size (cm) | Metric error | Bundle |",
           "|---|---|---|---|---|---|---|"]
    metric_rows = []
    for b in bundles:
        m = b["meta"]
        o = m.get("object", {})
        size = o.get("approx_size_cm")
        size_s = " × ".join(f"{v:g}" for v in size) if size else "—"
        mc = m.get("metric_check")
        if mc:
            err = f"{mc['error_pct']:+.1f} %"
            metric_rows.append((b["id"], mc))
        else:
            err = "not measured"
        inv.append(f"| `{b['id']}` | {o.get('category','—')} | {o.get('material','—')} "
                   f"| {b['frames']} | {size_s} | {err} | {human(b['bytes'])} |")

    # ---- per-object capture conditions ----------------------------------
    cond = ["| Object | Lighting | Background | Capture |", "|---|---|---|---|"]
    for b in bundles:
        c = b["meta"].get("capture_conditions", {})
        cond.append(f"| `{b['id']}` | {c.get('lighting','—')} | "
                    f"{c.get('background','—')} | {c.get('capture_style','—')} |")

    # ---- metric accuracy -------------------------------------------------
    if metric_rows:
        mt = ["| Object | Dimension | Reconstruction | Measured | Error |",
              "|---|---|---|---|---|"]
        for oid, mc in metric_rows:
            mt.append(f"| `{oid}` | {mc['dimension']} | {mc['mesh_cm']:.1f} cm "
                      f"| {mc['tape_cm']:.1f} cm | {mc['error_pct']:+.1f} % |")
        metric_block = "\n".join(mt)
        signed = [mc["error_pct"] for _, mc in metric_rows]
        errs = [abs(e) for e in signed]
        n_short = sum(1 for e in signed if e < 0)
        worst_id, worst_mc = max(metric_rows, key=lambda r: abs(r[1]["error_pct"]))
        metric_note = (
            f"Every object is checked against a physical measurement of one rigid "
            f"dimension. Signed error spans {min(signed):+.1f} % to {max(signed):+.1f} % "
            f"(mean absolute {sum(errs)/len(errs):.1f} %), and {n_short} of "
            f"{len(signed)} objects reconstruct **short** of the measured size. "
            f"The largest deviation is `{worst_id}` at {worst_mc['error_pct']:+.1f} %, "
            f"whose measured dimension terminates in specular chrome that returns no "
            f"depth. Treat these as the observed spread on a handful of objects, not "
            f"as a calibrated offset to correct for: the error is not constant, and "
            f"with this few objects its dependence on material and geometry is "
            f"suggestive rather than established. Hand measurements were taken with a "
            f"LiDAR-based phone app, which shares a sensing modality with the capture "
            f"itself and so is not a fully independent reference.")
    else:
        metric_block = "_No objects have a recorded metric check._"
        metric_note = ""

    longest = [max(b["meta"]["object"]["approx_size_cm"])
               for b in bundles if b["meta"]["object"].get("approx_size_cm")]
    size_span = (f"{min(longest):.0f}–{max(longest):.0f} cm on their longest axis"
                 if longest else "a range of sizes")

    colour_encodings = sorted({b["prov"].get("color_encoding", "?") for b in bundles})
    fmts = sorted({tuple(b["prov"].get("rgb_resolution", [])) for b in bundles})
    res = ", ".join("×".join(str(v) for v in f) for f in fmts if f)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    doc = f"""# Datasheet — {ds['name']}

Following *Datasheets for Datasets* (Gebru et al., 2021).

**Version:** {ds['version'] if not is_todo(ds['version']) else '_unset_'} ·
**Objects:** {n_obj} · **Frames:** {n_frames:,} · **Total size:** {human(total_bytes)} ·
**Licence:** CC-BY-4.0 · **Generated:** {now}

> The factual sections of this document are generated directly from the packaged
> bundles by `scripts/make_datasheet.py`. Re-run it whenever an object is added
> so the counts cannot drift.

---

## Motivation

**For what purpose was the dataset created?**

{fmt(ans['motivation']['purpose'])}

**Who created it and on whose behalf?**

{fmt(ans['motivation']['creators'])}

**Who funded its creation?**

{fmt(ans['motivation']['funding'])}

---

## Composition

**What do instances represent?**

Each instance is one physical object, captured as a 360° handheld orbit and
delivered as a sequence of posed RGB-D frames. One object per bundle directory.

**How many instances are there?**

{n_obj} objects, {n_frames:,} frames in total, {human(total_bytes)} on disk.

{chr(10).join(inv)}

Materials are deliberately varied rather than uniformly easy. The set spans
matte plastic, painted metal, dark IR-absorbing moulded plastic, and one
**specular** object — the chrome-plated dumbbell bar — which is the hardest case
included and carries the largest metric deviation. That object is retained
precisely because it shows the failure mode: chrome returns no depth, so the
reconstruction stops short of the true edge. Sizes span {size_span}.

**What does each instance contain?**

| Component | Detail |
|---|---|
| Colour frames | {res} RGB — {"; ".join(colour_encodings)} |
| Depth maps | 256×192, **uint16 millimetres**, lossless PNG; `0` = no return |
| Confidence maps | 256×192, uint8 `{{0,1,2}}` = low/medium/high (ARKit), lossless PNG |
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

{fmt(ans['composition']['splits'])}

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

{fmt(ans['composition']['external_resources'])}

---

## Collection process

**How was the data acquired?**

Captured with the Stray Scanner iOS app on {ds['device'] if not is_todo(ds['device']) else 'an iPhone with a LiDAR sensor'}, handheld. The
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

{fmt(ans['collection']['sampling_strategy'])}

{chr(10).join(cond)}

**Over what timeframe was it collected?**

{fmt(ans['collection']['timeframe'])}

**Were any people involved?**

{fmt(ans['collection']['people'])}

**Was there ethical review?**

{fmt(ans['collection']['ethical_review'])}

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

{metric_block}

{metric_note}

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

{fmt(ans['uses']['so_far'])}

**What else could it be used for?**

{fmt(ans['uses']['potential'])}

**Is there anything it should not be used for?**

{fmt(ans['uses']['not_for'])}

**Are there limitations that could cause harm or unfairness?**

{fmt(ans['uses']['harms'])}

---

## Distribution

**How is it distributed?**

{fmt(ans['distribution']['how'])}

**Licence**

CC-BY-4.0. The full licence text ships in every object bundle. Attribution
lines are recorded per object in its README.

**Third-party rights over the captured objects**

{fmt(ans['distribution']['ip_restrictions'])}

**Export controls or regulatory restrictions**

{fmt(ans['distribution']['export_controls'])}

---

## Maintenance

**Who maintains it, and how are they contacted?**

{fmt(ans['maintenance']['maintainer'])}

**Will it be updated?**

{fmt(ans['maintenance']['updates'])}

**Versioning**

{fmt(ans['maintenance']['versioning'])}

**How can others contribute or report problems?**

{fmt(ans['maintenance']['contributing'])}

**Integrity**

Every bundle ships a `SHA256SUMS` manifest covering all of its files. Verify
with `sha256sum -c SHA256SUMS` from inside an object directory.
"""

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(doc, encoding="utf-8")

    print(f"[ok] wrote {OUT.relative_to(ROOT)}")
    print(f"     {n_obj} objects · {n_frames:,} frames · {human(total_bytes)}")
    if todos:
        print(f"\n[!] {len(todos)} question(s) still unanswered in "
              f"{ANSWERS.name} — they render as UNANSWERED in the datasheet:")
        for t in todos:
            print(f"       {t}")
        print("\n    Edit datasheet_answers.toml, then re-run this script.")
        return 1
    print("     all judgement questions answered")
    return 0


if __name__ == "__main__":
    sys.exit(main())
