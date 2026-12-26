# CloneDiffusion on MLU590

[CloneDiffusion](https://huggingface.co/TryStar/CloneDiffusion/tree/56a2078d66e5e0748769989e0ba0796b93cc87c7) generates images from text with Stable Diffusion 1.5. The launcher uses the published Diffusers checkpoint and its PNDM scheduler.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/clone_diffusion/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/clone_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/clone_diffusion/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.62500** on MLU590 and **0.62500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model clone_diffusion
```
