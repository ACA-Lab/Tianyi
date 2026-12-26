# Luma IMM on MLU590

[Luma IMM](https://huggingface.co/lumaai/imm) generates a 256 × 256 image from an ImageNet class ID. The ImageNet checkpoint uses eight uniformly spaced steps and guidance 1.5. The denoiser and VAE run on the MLU. The sampler keeps its double-precision state on the CPU.

## Inference

From the repository root, choose a class from 0 to 999. The first run downloads the IMM checkpoint and [VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/luma_imm/run.sh --class-id 6 --seed 42 --output /outputs/imm.png
```

## Evaluation

```bash
python3 evaluation/imm_imagenetv2/evaluate_MLU590.py --model luma_imm
```

The evaluator downloads the ImageNetV2 matched-frequency split and selects the same 100 classes as the A100 run. It generates one image per class in batches of four with seeds 42–141, then computes KID and FID from Inception pool3 features on CPU. Results go to `outputs/luma_imm/imm_imagenetv2_mlu590/`. Use KID for comparison since FID is sensitive to the small sample size.
