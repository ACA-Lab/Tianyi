# RenderFormer v1.1 Swin Large

RenderFormer generates a scene-linear RGB image from an HDF5 scene at 256 × 256 using FP16 on one A100. [Author source](https://github.com/microsoft/renderformer/tree/c51f87083d0eebb806803fe32a357b8d9aefb085) · [Checkpoint and settings](config.json)

Example input · [cube-studio.h5](cube-studio.h5)

The example places a synthetic cube on a plane under a triangular area light.

```bash
bash tianyi/models/renderformer/run.sh --scene /workspace/tianyi/models/renderformer/cube-studio.h5 --output-dir /outputs/rendered
python3 evaluation/renderformer_hdr/evaluate.py
```

The evaluation downloads 100 fixed Google Scanned Objects meshes, places each in a Cornell-box scene, and renders paired Cycles references at 4,096 samples per pixel with adaptive sampling and OpenImageDenoise. The archived means were **0.0358992123** log-HDR MAE, **13.118760 dB** tone-mapped PSNR, and **0.603708** tone-mapped SSIM. [GSO meshes by Google LLC, CC BY 4.0](https://research.google/resources/datasets/scanned-objects-by-google-research/) · [Frozen scenes](../../../evaluation/renderformer_hdr/scenes.json)
