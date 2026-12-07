# 4× restoration on Commons football portraits

```sh
# NVIDIA A100
python3 evaluation/commons_football_sr/evaluate.py --model asasr

# MetaX C500 with MUXI_RENDER_DEVICE set to the allocated render node
python3 -m evaluation.commons_football_sr.evaluate_MUXIC500
```

The 42 reference images are 512 × 512 face crops from two July 2026 football events. The evaluator uses Pillow bicubic downsampling to create 128 × 128 inputs. Seeds are 42–83 in crop order. The score is the arithmetic mean of per-image RGB PSNR across the full frame. The accompanying RGB SSIM uses Gaussian weights, sigma 1.5 and population covariance. [Photos and attribution](../commons_football_reconstruction/sources.jsonl)
