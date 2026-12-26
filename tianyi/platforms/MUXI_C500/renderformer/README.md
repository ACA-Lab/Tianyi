# RenderFormer v1.1 Swin Large on MetaX C500

RenderFormer renders a scene-linear HDR image from scene geometry, materials, lighting and camera parameters stored in an HDF5 file. The C500 runner shares the A100 checkpoint and renders at 256 × 256 in FP16. It selects PyTorch's math SDPA kernel for attention on C500. [Checkpoint](https://huggingface.co/microsoft/renderformer-v1.1-swin-large/tree/d45d4531548a809ab8e5eb474cc7d89be3f90b34) · [Author source](https://github.com/microsoft/renderformer/tree/c51f87083d0eebb806803fe32a357b8d9aefb085)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Mount the directory containing your scene as `TIANYI_ASSET_DIR`.

```bash
TIANYI_ASSET_DIR=/path/to/scenes bash tianyi/platforms/MUXI_C500/renderformer/run.sh \
  --scene /assets/scene.h5 --output-dir /outputs/rendered
```

The evaluation uses 100 Google Scanned Objects scenes and the same Blender Cycles reference images as A100. The C500 run scored **0.03610** log-HDR MAE, **13.0247 dB** tone-mapped PSNR and **0.64313** tone-mapped SSIM. [Dataset preparation and evaluation](../../../../evaluation/renderformer_hdr/README.md)

```bash
python3 -m evaluation.renderformer_hdr.evaluate_MUXIC500 --reference-root /path/to/renderformer-reference
```
