# LTXV Spatial Upscaler 0.9.7 on MLU590

[LTXV](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7/tree/c96c168c2bd8bbc82c9fe8259e5f89f8b2ea293f) doubles the width and height of a video without changing the frame count. It encodes the frames with the LTX VAE, upsamples the latents and decodes them in BF16.

## Inference

The loader sorts filenames alphabetically. Use zero-padded numbers and dimensions divisible by 32. The command writes numbered PNGs to `outputs/upscaled/`.

Example input · [upscale-small](../../../models/ltxv_spatial_upscaler/upscale-small/)

```bash
tianyi/platforms/MLU_590/ltxv_spatial_upscaler/run.sh \
  --input-dir /workspace/tianyi/models/ltxv_spatial_upscaler/upscale-small \
  --output-dir /outputs/upscaled --seed 42
```

## Evaluation

The [DAVIS 2017 evaluation](../../../../evaluation/davis_spatial_upscale/README.md) uses 15 clips of 33 frames with seeds 42–56. It upscales each frame from 416 × 224 to 832 × 448 and averages RGB SSIM over frames, then clips.

```bash
python3 evaluation/davis_spatial_upscale/evaluate_MLU590.py --model ltxv_spatial_upscaler
```

Mean SSIM over 495 frames was 0.544842 on MLU590 and 0.544792 on A100.
