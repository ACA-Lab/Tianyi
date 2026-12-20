# Dreamlike Diffusion 1.0 on MLU590

[Dreamlike Diffusion 1.0](https://huggingface.co/dreamlike-art/dreamlike-diffusion-1.0/tree/9fb5a6463bf79d81152e715e8d2a8b988f96c790) is a Stable Diffusion model for illustrations and fantasy art. The launcher downloads the model and its DDIM configuration from Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/dreamlike_diffusion_1_0/config.json) use DDIM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/dreamlike_diffusion_1_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/dreamlike_diffusion_1_0/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.68750** on MLU590 and **0.68125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model dreamlike_diffusion_1_0
```
