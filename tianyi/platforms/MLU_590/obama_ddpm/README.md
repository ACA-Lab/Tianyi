# Obama portrait DDPM on MLU590

[Obama DDPM](https://huggingface.co/nroggendorff/obama) is an unconditional portrait generator. It samples a 128 × 128 image from noise without a text prompt. The [A100 settings](../../../models/obama_ddpm/config.json) use FP32 and 150 denoising steps per image.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The loader checks the Hugging Face snapshot at revision `b7e02904f46ad327f4eb2448abfcc41ac34641c5` against the [file hashes](config.json). Anonymous downloads returned HTTP 401 during verification. Use an account with access or an existing Hugging Face cache of this revision.

```sh
bash tianyi/platforms/MLU_590/obama_ddpm/run.sh --seed 42 --output-dir /outputs/obama_ddpm
```

## Evaluation

```sh
python3 evaluation/obama_portraits/evaluate_MLU590.py --model obama_ddpm
```

The [benchmark](../../../../evaluation/obama_portraits/README.md) compares 53 samples from seeds 42–94 with 53 public archive photo crops. Clean-FID extracts Inception features on MLU590. Cubic KID averages 100 subsets of 30 images per group. The small sample makes this an exploratory estimate.
