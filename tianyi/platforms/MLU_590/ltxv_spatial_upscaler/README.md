# LTXV Spatial Upscaler 0.9.7 (M001122)

Supply `8k + 1` ordered PNG or JPEG frames with dimensions divisible by 32. The MLU encoder uses channel concatenation at the VAE's final repeat.

```bash
bash tianyi/platforms/MLU_590/ltxv_spatial_upscaler/run.sh --input-dir /outputs/frames --output-dir /outputs/upscaled
python3 evaluation/davis_spatial_upscale/evaluate_MLU590.py --model ltxv_spatial_upscaler
```

The archived DAVIS spatial-upscaling proxy scored **0.5448420673635822 SSIM** across 495 frames.
