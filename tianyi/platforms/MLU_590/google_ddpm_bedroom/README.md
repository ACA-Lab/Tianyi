# Google DDPM Bedroom on MLU590

[Google DDPM Bedroom](https://huggingface.co/google/ddpm-bedroom-256/tree/d6ccd889ac8a4c072ae35e63fed664718cdaa060) generates 256 × 256 bedroom images from Gaussian noise. It was trained on LSUN Bedroom.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the [checkpoint and scheduler](../../../models/google_ddpm_bedroom/config.json) from Hugging Face. The UNet runs in FP32 on MLU for 1,000 steps. A CPU Philox generator supplies the initial noise and 999 variance draws.

```sh
bash tianyi/platforms/MLU_590/google_ddpm_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/google_ddpm_bedroom
```

## Evaluation

```sh
python3 evaluation/clean_fid/evaluate_MLU590.py --model google_ddpm_bedroom
```

[Clean-FID](../../../../evaluation/clean_fid/README.md) generates 100 images with seeds 42–141 and computes FID and KID against the 300 original JPEGs from [LSUN Bedroom validation](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes). The CPU scorer uses batches of 32.
