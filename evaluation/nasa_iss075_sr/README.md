# ISS075 4× still-image super-resolution

Ten public-domain photographs from the NASA Johnson Space Center Earth Science and Remote Sensing Unit cover scenes photographed from the ISS on October 13–25, 2026. The evaluator center-crops the largest square, resizes it to 512 × 512 with Lanczos and creates a 128 × 128 bicubic input. It uses seeds 42 through 51 in manifest order. [NASA Gateway](https://eol.jsc.nasa.gov/) · [Source photographs](photos.json)

The scorer compares the 512 × 512 output with its paired reference in RGB uint8. It reports the mean of ten per-image PSNR values and the mean of ten full-image SSIM values, using Gaussian weights with σ = 1.5, population covariance and a pixel range of 255.

## MetaX C500

The C500 evaluator downloads the same ten NASA photographs and runs the shared SeedVR2 workflow over the same input pairs and seeds. It writes the requests, upscaled images and PSNR and SSIM results under `outputs/seedvr2_1p4b/nasa_iss075_sr_muxic500`.

```sh
python3 evaluation/nasa_iss075_sr/evaluate_MUXIC500.py --model seedvr2_1p4b
```
