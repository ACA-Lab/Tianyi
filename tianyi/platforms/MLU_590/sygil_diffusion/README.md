# Sygil Diffusion on MLU590

[Sygil Diffusion](https://huggingface.co/Sygil/Sygil-Diffusion/tree/75d3a90517684db7100bb912e2cd95a87e5ae82a) is a Stable Diffusion model for text-to-image generation. The launcher downloads its Diffusers components and Euler scheduler from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image with an FP16 text encoder and UNet and an FP32 VAE decoder. The [A100 and MLU settings](../../../models/sygil_diffusion/config.json) use Euler with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/sygil_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sygil_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.62500** on MLU590 and **0.62500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sygil_diffusion
```
