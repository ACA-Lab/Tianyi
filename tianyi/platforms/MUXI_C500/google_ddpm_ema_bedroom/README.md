# Google EMA DDPM Bedroom on MetaX C500

This unconditional DDPM uses Google's EMA checkpoint to generate 256 × 256 bedroom images. Both platforms run in FP32 with the published scheduler, 1,000 steps, and one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/google/ddpm-ema-bedroom-256/tree/df329a8d5319a212e813ba83427e4af56760c35f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_ema_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/ema-bedroom
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images, from seeds 42 through 141, with the 300 LSUN bedroom validation images. Both platforms score on the accelerator with batches of 16. The archived primary FID was 77.3302 on C500 and 75.6914 on A100. [LSUN validation archive](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_bedroom
```
