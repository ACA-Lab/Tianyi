# DAVIS pixel upscaling

The evaluator downloads [DAVIS 2017](https://davischallenge.org/davis2017/code.html)
and creates low-resolution guides from 17 consecutive frames per clip.
This is a synthetic restoration diagnostic. Only validation windows 0, 49
and 99 contribute to the mean. Window 4 is reported separately.

## MetaX C500

Follow the [C500 inference setup](../../tianyi/platforms/MUXI_C500/ltx23_pixel_upscaler/README.md#inference)
and run from the repository root.

```sh
python3 -m evaluation.davis_pixel_upscaler.evaluate_MUXIC500
```

## A100

Use the [A100 image](../../tianyi/models/ltx23_pixel_upscaler/README.md)
and run the same two scales.

```sh
python3 evaluation/davis_pixel_upscaler/evaluate.py
```

## Scores

At ×4 the evaluator adds a 32-pixel reflection border before downsampling
and removes it after upscaling. Both scales use the same 576 × 320 RGB
reference. The evaluator averages frame scores within each clip, then gives
each of the three clips equal weight. `metrics.json` includes the per-clip
results and a Lanczos baseline for each scale.

| Scale | A100 PSNR (dB) | C500 PSNR (dB) | A100 SSIM | C500 SSIM |
| --- | ---: | ---: | ---: | ---: |
| ×2 | 15.6359 | 15.6364 | 0.286515 | 0.285873 |
| ×4 | 13.5174 | 13.5338 | 0.204485 | 0.203758 |
