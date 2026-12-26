# Guohua Diffusion on MLU590

Guohua Diffusion generates images in the style of traditional Chinese paintings.
The UNet, text encoder and VAE run in FP16.
GroupNorm computes the mean, centered variance and affine transform in FP32 before returning FP16 activations.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/Langboat/Guohua-Diffusion/tree/5f27a521c8d55bdcc9066d45475f2f703c5d3d78) from Hugging Face.
The [A100 configuration](../../../models/guohua_diffusion/config.json) sets
512 × 512 resolution, 50 PNDM steps and guidance 7.5. Both platforms
generate the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/guohua_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/guohua_diffusion/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model guohua_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object prompts.
MLU590 scored **0.6625** and A100 scored **0.6375**.
