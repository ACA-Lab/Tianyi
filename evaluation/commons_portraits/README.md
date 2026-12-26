# Commons 2025 portrait super-resolution

The 96 portraits come from WikiPortraits at Wikimania and the Frankfurt Book Fair in 2025. Each source record includes the credit, license, capture date, crop rectangle and Wikimedia file page. Pillow crops the original thumbnail and resizes it to 512 × 512 with Lanczos. The public thumbnail for sample 081 changed after evaluation. Its archived crop is available under CC BY 4.0. [Source records](sources.jsonl) · [Sample 081 and credit](https://github.com/ACA-Lab/Tianyi/releases/tag/commons2025-portraits-v1)

```sh
python3 evaluation/commons_portraits/evaluate.py --model clearreality_v1
```

On MetaX C500, set `MUXI_RENDER_DEVICE` and choose the command for your model.
[UltraSharpV2](../../tianyi/platforms/MUXI_C500/ultrasharp_v2/README.md)
uses Spandrel 0.4.1 for both inference and evaluation.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model clearreality_v1
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model diffbir_v1_general
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model jasper_flux_upscaler
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model qai_realesrgan_general_x4v3
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model ultrasharp
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model ultrasharp_v2
```

For 4× super-resolution, Pillow downsamples each reference to 128 × 128 using bicubic interpolation. The evaluator scores each 512 × 512 reconstruction after rounding to 8-bit RGB. PSNR covers every channel and pixel. SSIM uses a Gaussian window with sigma 1.5 and population covariance. The output directory contains 96 PNGs, per-image scores, and the mean and median of each metric.

[Jasper FLUX.1-dev ControlNet](../../tianyi/platforms/MUXI_C500/jasper_flux_upscaler/README.md)
uses empty prompts and seeds 42–137. With the same 96 portraits, C500 averaged
24.322478 dB PSNR and 0.733323 SSIM. A100 averaged 24.453163 dB and 0.736304.

[DiffBIR v1 general](../../tianyi/platforms/MUXI_C500/diffbir_v1_general/README.md)
uses seeds 42–137 in portrait order. In this supplementary 96-image comparison,
the mean RGB PSNR was 23.697578 dB on A100 and 23.501653 dB on C500.
Mean SSIM was 0.569501 and 0.551631, respectively.
