# Copyright 2026 Michael Fowler
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
package_dataset.py — Build the final, publishable per-object dataset folder.

    python scripts/package_dataset.py --name object02 \
        --object-id dumbbell_spinlock_01 \
        --category dumbbell --material "steel, chrome and cast iron" \
        --deformable false --size 53.5 19.8 11.2 \
        --lighting "indoor, warm ceiling light" \
        --background "patterned wool rug" \
        --capture-style "handheld 360 orbit, ~0.5 m" \
        --attribution "Micke Fowler, 2026 (CC-BY-4.0)"

Takes processed/<name>/ (output of stray_convert.py, verified with
verify_fusion.py) and produces dataset/<object_id>/:

    color/ depth/ confidence/    the frames
    cameras.json trajectory.json per-frame poses + intrinsics
    imu.csv                      raw IMU
    metadata.json                schema-validated, human fields filled
    fusion/                      mesh + point cloud + isolated object
    README.md                    filled from templates/README_TEMPLATE.md
    LICENSE                      CC-BY-4.0
    SHA256SUMS                   integrity manifest

SAFETY: refuses to publish if metadata still contains TODO placeholders or
fails schema validation. Publishing a dataset with unfilled capture conditions
is worse than not publishing it, because consumers cannot tell what they have.
Override with --allow-todo only for a dry run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import jsonschema
from PIL import Image
from tqdm import tqdm

import stray_format as sf


LOCAL_PATH_MARKERS = (
    "/home/",
    "/mnt/",
    "/Users/",
    "C:\\Users",        # literal Windows path, e.g. in markdown
    "C:\\\\Users",      # the same path inside JSON, where "\" is escaped to "\\"
    "wsl.localhost",    # \\wsl.localhost\... UNC paths
)


def find_path_leaks(out: Path) -> list[str]:
    """Text files in the bundle that expose a local filesystem path.

    The converter's manifest legitimately records where a capture came from, but
    those paths carry the packager's username and directory layout and must not
    reach anyone who downloads the dataset. Fails the package rather than
    quietly publishing them.
    """
    leaks = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".md", ".csv"):
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for pat in LOCAL_PATH_MARKERS:
                if pat in text:
                    leaks.append(f"{p.relative_to(out).as_posix()} contains {pat!r}")
    return leaks


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def build_metadata(proc: Path, args) -> dict:
    """Start from the converter's stub and overlay the human-supplied fields."""
    meta = json.loads((proc / "metadata.json").read_text())
    meta["object_id"] = args.object_id

    o = meta["object"]
    if args.category:
        o["category"] = args.category
    if args.material:
        o["material"] = args.material
    if args.deformable is not None:
        o["deformable"] = args.deformable
    if args.size:
        o["approx_size_cm"] = [float(v) for v in args.size]
    if args.notes:
        o["notes"] = args.notes

    if args.metric_mesh_cm and args.metric_tape_cm:
        meta["metric_check"] = {
            "dimension": args.metric_dimension or "longest rigid span",
            "mesh_cm": float(args.metric_mesh_cm),
            "tape_cm": float(args.metric_tape_cm),
            "error_pct": round((float(args.metric_mesh_cm) - float(args.metric_tape_cm))
                               / float(args.metric_tape_cm) * 100, 2),
        }

    c = meta["capture_conditions"]
    if args.lighting:
        c["lighting"] = args.lighting
    if args.background:
        c["background"] = args.background
    if args.capture_style:
        c["capture_style"] = args.capture_style
    if args.device:
        c["device"] = args.device

    # Record the attribution IN the data. Downstream documents previously fell
    # back to a hardcoded default when they could not find it, which is how a
    # stale name survived a rename everywhere else.
    meta.setdefault("provenance", {})["attribution"] = (
        args.attribution or f"{args.object_id} (CC-BY-4.0)")
    return meta


def find_todos(meta: dict) -> list[str]:
    todo = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else k)
        elif isinstance(node, str) and node.strip().upper() == "TODO":
            todo.append(path)

    walk(meta, "")
    return todo


def fill_readme(template: Path, meta: dict, manifest: dict, attribution: str,
                color_ext: str = "jpg", color_quality: int = 92) -> str:
    o, c = meta["object"], meta["capture_conditions"]
    size = o.get("approx_size_cm")
    subs = {
        "{OBJECT_ID}": meta["object_id"],
        "{CATEGORY}": o.get("category", "—"),
        "{MATERIAL}": o.get("material", "—"),
        "{DEFORMABLE}": ("yes" if o.get("deformable") else "no")
                        if o.get("deformable") is not None else "—",
        "{SIZE_CM}": " x ".join(f"{v:g}" for v in size) if size else "—",
        "{LIGHTING}": c.get("lighting", "—"),
        "{BACKGROUND}": c.get("background", "—"),
        "{DEVICE}": c.get("device", "—"),
        "{CAPTURE_STYLE}": c.get("capture_style", "—"),
        "{FRAME_COUNT}": str(meta.get("frames", {}).get("count", "—")),
        "{ATTRIBUTION_LINE}": attribution or f"{meta['object_id']} (CC-BY-4.0)",
        "{COLOR_EXT}": color_ext,
        "{COLOR_ENCODING}": ("lossless PNG" if color_ext == "png" else
                             f"JPEG quality {color_quality}, 4:4:4 chroma"),
    }
    mc = meta.get("metric_check") or {}
    if mc:
        err = (mc["mesh_cm"] - mc["tape_cm"]) / mc["tape_cm"] * 100
        subs["{METRIC_DIMENSION}"] = mc.get("dimension", "longest rigid span")
        subs["{METRIC_MESH_CM}"] = f"{mc['mesh_cm']:.1f}"
        subs["{METRIC_TAPE_CM}"] = f"{mc['tape_cm']:.1f}"
        subs["{METRIC_ERROR}"] = f"{err:+.1f} %"
    else:
        subs["{METRIC_DIMENSION}"] = "—"
        subs["{METRIC_MESH_CM}"] = "—"
        subs["{METRIC_TAPE_CM}"] = "not yet measured"
        subs["{METRIC_ERROR}"] = "pending"
    text = template.read_text(encoding="utf-8")
    for k, v in subs.items():
        text = text.replace(k, str(v))
    return text


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="folder under processed/")
    ap.add_argument("--object-id", default=None,
                    help="published slug (default: --name)")
    ap.add_argument("--out", default=None)
    # object attributes
    ap.add_argument("--category")
    ap.add_argument("--material")
    ap.add_argument("--deformable", type=lambda s: s.lower() == "true", default=None,
                    help="true/false")
    ap.add_argument("--size", nargs=3, metavar=("L", "W", "H"),
                    help="approximate size in cm")
    ap.add_argument("--notes", default=None)
    # capture conditions
    ap.add_argument("--lighting")
    ap.add_argument("--background")
    ap.add_argument("--capture-style")
    ap.add_argument("--device")
    ap.add_argument("--attribution", default="")
    # metric-scale check
    ap.add_argument("--metric-dimension", default=None,
                    help='e.g. "bar length, endpoint to endpoint"')
    ap.add_argument("--metric-mesh-cm", type=float, default=None)
    ap.add_argument("--metric-tape-cm", type=float, default=None)
    # colour encoding. Depth/confidence are always lossless PNG regardless.
    ap.add_argument("--color-format", choices=("jpg", "png"), default="jpg",
                    help="colour frame encoding (default jpg; the source frames "
                         "came from a lossy H.264 video, so PNG mostly preserves "
                         "compression artefacts at ~10x the size)")
    ap.add_argument("--color-quality", type=int, default=92,
                    help="JPEG quality for colour frames (default 92, 4:4:4)")
    ap.add_argument("--allow-todo", action="store_true",
                    help="dry-run escape hatch; do NOT use for a real release")
    args = ap.parse_args()
    args.object_id = args.object_id or args.name

    proc = root / "processed" / args.name
    if not (proc / "metadata.json").exists():
        raise SystemExit(f"no converted capture at {proc} — run stray_convert.py first")
    out = Path(args.out) if args.out else root / "dataset" / args.object_id

    manifest = json.loads((proc / "manifest.json").read_text())
    meta = build_metadata(proc, args)

    # ---- validate before writing anything ---------------------------------
    schema = json.loads((root / "schema" / "metadata.schema.json").read_text())
    jsonschema.validate(meta, schema)
    todos = find_todos(meta)
    if todos:
        msg = "metadata still has TODO placeholders: " + ", ".join(todos)
        if not args.allow_todo:
            raise SystemExit(
                f"[refused] {msg}\n"
                f"          Fill them via CLI flags (see --help). Publishing a "
                f"dataset with unspecified capture conditions makes it unusable.")
        print(f"[warn] {msg} (continuing because --allow-todo)")

    # ---- copy payload ------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)

    # DEPTH AND CONFIDENCE MUST STAY LOSSLESS PNG.
    # depth is uint16 metric millimetres and confidence is the categorical set
    # {0,1,2}; JPEG would quantise both into silently wrong numbers. Only the
    # colour frames may be re-encoded, and only because they were decoded from
    # an H.264 video in the first place — storing that already-lossy image in
    # PNG costs ~3.7 MB/frame to losslessly preserve compression artefacts.
    for sub in ("depth", "confidence"):
        src = proc / sub
        if src.exists():
            dst = out / sub
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)

    color_src = proc / "color"
    color_dst = out / "color"
    if color_dst.exists():
        shutil.rmtree(color_dst)
    color_dst.mkdir(parents=True, exist_ok=True)
    color_ext = "png" if args.color_format == "png" else "jpg"
    n_color = 0
    if color_src.exists():
        frames = sorted(color_src.glob("*.png"))
        for f in tqdm(frames, desc=f"colour -> {color_ext}"):
            if args.color_format == "png":
                shutil.copyfile(f, color_dst / f.name)
            else:
                with Image.open(f) as im:
                    im.convert("RGB").save(color_dst / f"{f.stem}.jpg",
                                           quality=args.color_quality,
                                           subsampling=0, optimize=True)
            n_color += 1
    for f in ("cameras.json", "trajectory.json", "imu.csv"):
        if (proc / f).exists():
            shutil.copyfile(proc / f, out / f)

    fusion_src = proc / "fusion"
    if fusion_src.exists():
        (out / "fusion").mkdir(exist_ok=True)
        for f in fusion_src.glob("*.ply"):
            shutil.copyfile(f, out / "fusion" / f.name)

    preview = root / "renders" / f"{args.name}_object.png"
    if preview.exists():
        shutil.copyfile(preview, out / "preview.png")

    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    # The DATA is CC-BY-4.0. The repo's root LICENSE (PolyForm Noncommercial 1.0.0 now; MIT before) covers the code,
    # so the bundle must take the CC-BY text explicitly, not whatever is at root.
    shutil.copyfile(root / "LICENSE-DATA-CC-BY-4.0.txt", out / "LICENSE")

    tpl = root / "templates" / "README_TEMPLATE.md"
    (out / "README.md").write_text(
        fill_readme(tpl, meta, manifest, args.attribution,
                    color_ext, args.color_quality), encoding="utf-8")

    # Provenance: how this bundle was produced.
    # Record only the capture's IDENTITY, never absolute paths. The converter's
    # manifest holds local paths like /home/<user>/... and
    # /mnt/c/Users/<user>/Downloads/... — publishing those would hand every
    # downloader the packager's username and directory layout.
    raw_id = Path(manifest.get("source_raw_dir") or "").name or None
    (out / "provenance.json").write_text(json.dumps({
        "packaged_utc": datetime.now(timezone.utc).isoformat(),
        "internal_format_version": sf.INTERNAL_FORMAT_VERSION,
        "capture_id": raw_id,
        "color_encoding": ("PNG (lossless)" if color_ext == "png" else
                           f"JPEG quality {args.color_quality}, 4:4:4 — source "
                           f"frames were decoded from H.264 and already lossy"),
        "n_frames": manifest.get("n_frames_written"),
        "stride": manifest.get("stride"),
        "rgb_resolution": manifest.get("rgb_resolution"),
        "depth_resolution": manifest.get("depth_resolution"),
        "pose_convention": manifest.get("pose_convention"),
        "per_frame_intrinsics": manifest.get("per_frame_intrinsics"),
    }, indent=2))

    # ---- checksums ---------------------------------------------------------
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            lines.append(f"{_sha256(p)}  {p.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")

    # ---- leak guard: no local paths may reach the published bundle ---------
    leaks = find_path_leaks(out)
    if leaks:
        raise SystemExit("[refused] local filesystem paths would be published:\n  "
                         + "\n  ".join(leaks))

    n_files = len(lines)
    def mb(pattern):
        return sum(f.stat().st_size for f in out.glob(pattern) if f.is_file()) / 1e6
    size_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"[ok] packaged -> {out}")
    print(f"     object_id : {meta['object_id']}")
    print(f"     frames    : {meta.get('frames', {}).get('count')}")
    print(f"     colour    : {n_color} x .{color_ext}  ({mb('color/*'):.0f} MB)")
    print(f"     depth+conf: {mb('depth/*') + mb('confidence/*'):.1f} MB (lossless PNG)")
    print(f"     files     : {n_files}  ({size_mb:.0f} MB total)")
    print(f"     license   : {meta['license']}")
    print(f"     validated : schema OK, no TODOs, no local paths leaked")


if __name__ == "__main__":
    main()
