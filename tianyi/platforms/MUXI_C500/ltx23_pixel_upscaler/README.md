# LTX-2.3 Pixel Spatial Upscaler on MetaX C500

The [LTX-2.3 IC-LoRA adapters](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Pixel-Spatial-Upscaler)
increase the spatial resolution of a 17-frame video. The first run downloads
the selected adapter, base checkpoint and Gemma text encoder from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Use 288 × 160 inputs for ×2 or 160 × 96 for ×4.

Example input · [upsample-frames](../../../models/ltx23_pixel_upscaler/upsample-frames/)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_pixel_upscaler/run.sh \
  --scale 2 \
  --guides /workspace/tianyi/models/ltx23_pixel_upscaler/upsample-frames --seed 42 \
  --output /outputs/upscaled.mp4
```

The [A100 workflow](../../../models/ltx23_pixel_upscaler/workflow.json)
uses 50 Euler steps, guidance 4 and a CPU VAE. The output is a 24 fps MP4.

## Evaluation

The [DAVIS diagnostic](../../../../evaluation/davis_pixel_upscaler/README.md)
reports RGB PSNR and SSIM for both scales. Three clips contribute to the mean.
A fourth clip is reported separately.

```sh
python3 -m evaluation.davis_pixel_upscaler.evaluate_MUXIC500
```
