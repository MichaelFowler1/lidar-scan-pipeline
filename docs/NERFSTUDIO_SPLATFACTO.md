# Nerfstudio + splatfacto on an RTX 3080 (10 GB) — SET UP, DON'T RUN YET

This is the **optional Gaussian-Splatting path**. Nothing here has been run in
this environment. It is documented so you can turn it on deliberately once you
have a real capture and want photorealistic novel views. The TSDF fusion in
`verify_fusion.py` is enough for quality control; splatfacto is for the "pretty
renders / novel-view synthesis" deliverable.

## Why it's deferred

`nerfstudio` pulls `gsplat`, which compiles CUDA kernels. That needs the **CUDA
toolkit (`nvcc`)**, which is not installed here and requires `sudo apt` (this
session had no passwordless sudo). So installation is a deliberate step you run,
not something the scaffolding did silently.

## 1. Install the CUDA toolkit (one-time, needs your sudo)

```bash
# Inside WSL Ubuntu 24.04. nvcc must match a version <= your driver's CUDA (13.3).
sudo apt update
sudo apt install -y build-essential cmake ninja-build
# Then install a CUDA toolkit. Simplest: conda-provided nvcc (no root needed):
#   conda create -n nerf python=3.11 && conda activate nerf
#   conda install -c nvidia cuda-toolkit
# OR the apt/runfile toolkit from developer.nvidia.com/cuda-downloads (WSL-Ubuntu).
nvcc --version   # confirm before continuing
```

> Tip: gsplat/tinycudann builds are smoothest on **Python 3.11** with a CUDA
> toolkit whose major version matches your torch CUDA build (`torch.version.cuda`
> here = **13.0**). A dedicated conda env avoids disturbing this project's venv.

## 2. Install nerfstudio

```bash
pip install nerfstudio          # pulls gsplat; compiles on first run
# tinycudann is only needed for nerfacto-style hash grids, NOT for splatfacto.
```

## 3. Get your scan into nerfstudio format

You already have poses — no COLMAP needed. Generate `transforms.json` from the
normalized data:

```bash
python scripts/export_nerfstudio.py --name <object>
# writes processed/<object>/transforms.json referencing color/*.png
```

Then point nerfstudio at that folder:

```bash
ns-train splatfacto --data processed/<object>
```

## 4. RTX 3080 (10 GB) VRAM budget — caps to stay under 10 GB

Splatfacto memory scales with **image resolution × number of images × number of
Gaussians**. On 10 GB, single small object, start conservative:

| Lever | Recommendation on 10 GB | Flag |
|-------|-------------------------|------|
| Image resolution | Downscale so max side ≈ 1000–1200 px | `--pipeline.datamanager.camera-res-scale-factor 0.5` (or pre-downscale) |
| Images cached on GPU | Keep on CPU | `--pipeline.datamanager.images-on-gpu False` |
| Model size | Use `splatfacto`, **not** `splatfacto-big** | choose model at CLI |
| Gaussian growth | Cull/limit densification | `--pipeline.model.cull-alpha-thresh 0.1`, raise `--pipeline.model.densify-grad-thresh` |
| Scene extent | Single object → keep tight; mask background | crop / use near-far |
| Batch (rays/px) | Lower if OOM | reduce `--pipeline.datamanager.train-num-rays-per-batch` |

Practical starting command:

```bash
ns-train splatfacto \
  --data processed/<object> \
  --pipeline.datamanager.images-on-gpu False \
  --pipeline.datamanager.camera-res-scale-factor 0.5 \
  --viewer.quit-on-train-completion True
```

Watch `nvidia-smi -l 1` in another shell. If you OOM: halve the resolution again,
then reduce densification. A tightly-framed single object at ~1000 px typically
trains fine in <10 GB; full-room scenes will not.

## 5. Export the splat

```bash
ns-export gaussian-splat --load-config outputs/<...>/config.yml --output-dir dataset/<object>/splat/
```

## Convention gotcha (already handled by export_nerfstudio.py)

Nerfstudio's `transforms.json` uses **OpenGL/Blender camera axes** (+X right,
+Y up, +Z back). Our normalized poses are **OpenCV** (+Z forward, +Y down). The
exporter flips the camera's Y and Z axes (`diag(1,-1,-1,1)`) when writing
`transform_matrix`. If splats come out mirrored or inside-out, that flip is the
first thing to re-check against a real capture.
