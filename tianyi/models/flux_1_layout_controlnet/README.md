# FLUX.1 Layout ControlNet

Generate an RGB image from a semantic layout on one A100. The launcher uses the shared CUDA 12.4 image and downloads the ControlNet from Hugging Face and the matching FLUX.1-dev base from ModelScope. [ControlNet](https://huggingface.co/manycore-research/FLUX.1-Layout-ControlNet/tree/959cc24751d52088a6d70f6e9fe521c793324e6c) · [Settings](config.json)

Example input · [room-layout.png](room-layout.png)

```bash
bash tianyi/models/flux_1_layout_controlnet/run.sh \
  --layout /workspace/tianyi/models/flux_1_layout_controlnet/room-layout.png --prompt 'A modern furnished living room.' \
  --seed 42 --output /outputs/living_room.png
```

The archived SpatialGen evaluation measured **10.85311857587945 dB** PSNR for scene 00000, frame 0. The evaluator downloads the published scene archive, uses the matching RGB frame as the pixel reference, and writes the generated image and score. This single-image proxy measures pixel agreement for a generic room prompt. [Evaluation protocol](../../../evaluation/spatialgen_layout/README.md)
