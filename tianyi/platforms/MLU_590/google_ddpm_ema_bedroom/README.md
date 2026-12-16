# Google DDPM EMA Bedroom on MLU590

[Google DDPM EMA Bedroom](https://huggingface.co/google/ddpm-ema-bedroom-256/tree/df329a8d5319a212e813ba83427e4af56760c35f) uses an exponential moving average of the UNet weights trained on LSUN Bedroom. It generates 256 × 256 images from noise.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [checkpoint and scheduler](../../../models/google_ddpm_ema_bedroom/config.json) from Hugging Face. The UNet runs in FP32 on MLU for 1,000 steps. A CPU Philox generator supplies the initial noise and 999 variance draws.

```sh
bash tianyi/platforms/MLU_590/google_ddpm_ema_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_ema_bedroom
```

## Evaluation

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_ema_bedroom
```

[Clean-FID](../../../../evaluation/clean_fid/README.md) generates 100 images with seeds 42–141 and computes FID and KID against the 300 original JPEGs from [LSUN Bedroom validation](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes). The CPU scorer uses batches of 16.
