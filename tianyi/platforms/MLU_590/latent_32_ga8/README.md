# Latent 32 GA-8 on MLU590

[Latent 32 GA-8](https://huggingface.co/Likalto4/latent_32_ga-8/tree/564aed87c08832961cbcbaf2fb26e26ed3495753) generates synthetic mammography previews without a prompt. It runs 1,000 DDPM steps in FP32 on one MLU590 and decodes the latent with the Stable Diffusion 1.4 VAE.

## Inference

The command saves a 512 × 512 grayscale preview to `outputs/synthetic/0000.png`. Increase `--count` to generate more images with consecutive seeds.

```bash
tianyi/platforms/MLU_590/latent_32_ga8/run.sh \
    --seed 42 --count 1 --output-dir /outputs/synthetic
```

## Evaluation

The evaluator generates 100 images with seeds 42–141 and prepares one reference per patient from [IMDB 2.0](https://ibdc.dbt.gov.in/ibia/media/data/IBDCI_100004/IBIA/IBIAP_1000000044/MAMOS_1000000050/IMDB_V2.tar.gz). Both platforms use Clean-FID on CPU to compute FID and KID.

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model latent_32_ga8
```

FID was 249.447557 on MLU590 and 256.784426 on A100. Lower is better.
