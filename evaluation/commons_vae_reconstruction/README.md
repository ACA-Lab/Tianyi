# Commons portrait VAE reconstruction

```sh
python3 evaluation/commons_vae_reconstruction/evaluate.py --model sd_vae_ft_ema
```

On MetaX C500, set `MUXI_RENDER_DEVICE` and run with the shared C500 image.

```sh
python3 -m evaluation.commons_vae_reconstruction.evaluate_MUXIC500 --output-dir outputs/sd_vae_ft_ema
```

The evaluator uses the 96 Commons portrait crops at their full 512 × 512 resolution. Inputs are normalized to [−1, 1]. The VAE encodes the posterior mode and returns rounded, clipped 8-bit RGB pixels. Each image contributes one PSNR and one SSIM value. SSIM uses a uniform 7 × 7 window, with channels averaged. [Portrait sources and licenses](../commons_portraits/sources.jsonl)

Clean-FID 0.1.35 extracts 2,048-dimensional Inception features on CPU in batches of eight. The cubic KID estimate uses all 96 pairs and excludes matching-position cross terms between each source and its reconstruction. Results include per-image scores, reconstruction PNGs and feature arrays.
