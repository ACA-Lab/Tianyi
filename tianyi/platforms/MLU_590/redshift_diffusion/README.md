# Redshift Diffusion on MLU590

[Redshift Diffusion](https://huggingface.co/nitrosocke/redshift-diffusion/tree/80837fe18df05807861ab91c3bad3693c9342e4c) creates 3D render-style images from text. The launcher uses the Diffusers checkpoint on Hugging Face.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/redshift_diffusion/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/redshift_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/redshift_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.68125** on MLU590 and **0.65625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model redshift_diffusion
```
