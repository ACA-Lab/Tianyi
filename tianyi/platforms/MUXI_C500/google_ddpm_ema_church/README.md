# Google EMA DDPM Church on MetaX C500

This unconditional DDPM uses Google's EMA checkpoint to generate 256 × 256 church exteriors. The launcher preserves the validated FP32 weights, 1,000 DDPM steps and the C500 runtime's A100-compatible random generator. [Published checkpoint](https://huggingface.co/google/ddpm-ema-church-256/tree/adb3310e276abf2c09ef3e2bb8b1946b47b1468d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_ema_church/run.sh --seed 42 --count 1 --output-dir /outputs/ema-church
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 images generated with seeds 42 through 141 with the 300-image LSUN church outdoor validation split. Both platforms score on the CPU with batches of 16 and KID seed 0. CPU rescoring gave FID 77.5479 for the archived C500 images and 77.5187 for the archived A100 images. [LSUN validation archive](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_church
```
