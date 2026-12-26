# Bored Apes DDPM 128 on MLU590

This unconditional DDPM generates 128 × 128 ape avatars. Both platforms use the pinned UNet and scheduler in FP32, take 1,000 denoising steps and seed each image's accelerator generator separately. [Checkpoint](https://huggingface.co/CCMat/ddpm-bored-apes-128/tree/25c5669747c59291293639b95787542ec9283d45)

## Inference

Run from the repository root with the shared MLU590 image. The launcher downloads the pinned model from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/ddpm_bored_apes_128/run.sh --output-dir /outputs/bored_apes
```

## Evaluation

Clean-FID compares 100 generated images with 99 deduplicated Mutant Ape Yacht Club references. Inception features are extracted on MLU590. The archived run recorded **FID 110.23106** and **KID 0.05588491**. [Reference protocol](../../../../evaluation/mayc/README.md)

```sh
python3 evaluation/mayc/evaluate_MLU590.py --model ddpm_bored_apes_128
```
