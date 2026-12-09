# DAVIS 2× spatial upscaling

```sh
python3 evaluation/davis_spatial_upscale/evaluate.py --model ltxv_spatial_upscaler
```

On MetaX C500, use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.davis_spatial_upscale.evaluate_MUXIC500 --model ltxv_spatial_upscaler
```

The evaluator downloads the DAVIS 2017 train/validation 480p archive. It reads 15 windows of 33 consecutive frames, center-crops each RGB frame to 832 × 448 and downsamples it to 416 × 224 with Lanczos. The LTX VAE samples the low-resolution posterior with CUDA seed 42 plus the zero-based window position. It uses 512-pixel spatial tiles at stride 448 and 16-frame temporal tiles at stride 8. The decode timestep and noise scale are zero. [DAVIS 2017](https://davischallenge.org/davis2017/code.html)

The primary score is full-frame RGB SSIM using an 11 × 11 Gaussian with σ = 1.5 and reflected borders. Frame metrics are averaged within each window, then equally across the 15 windows. The evaluator also reports MSE and PSNR for the learned upscaler, the deterministic high-resolution VAE roundtrip, and bicubic and Lanczos interpolation. Predictions are scored on RGB pixels before video compression.

| A100 result | SSIM | PSNR (dB) |
| --- | ---: | ---: |
| LTXV Spatial Upscaler | 0.544792 | 20.061548 |
| VAE roundtrip | 0.625023 | 21.578933 |
| Bicubic | 0.903384 | 31.534888 |
| Lanczos | 0.911036 | 32.010177 |
