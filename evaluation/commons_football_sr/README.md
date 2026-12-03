# 4× restoration on Commons football portraits

```sh
python3 evaluation/commons_football_sr/evaluate.py --model asasr
```

The 42 reference images are 512 × 512 face crops from two July 2026 football events. The evaluator uses Pillow bicubic downsampling to create 128 × 128 inputs. Seeds are 42–83 in crop order. The score is the arithmetic mean of per-image RGB PSNR across the full frame. The accompanying RGB SSIM uses Gaussian weights, sigma 1.5 and population covariance. [Photos and attribution](../commons_football_reconstruction/sources.jsonl)
