# epiCRealism on MLU590

[epiCRealism](https://huggingface.co/emilianJR/epiCRealism/tree/6522cf856b8c8e14638a0aaa7bd89b1b098aed17) is a Stable Diffusion model for photorealistic images. Both platforms load the Diffusers weights from Hugging Face and switch the original PNDM scheduler to DDIM.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/epic_realism/config.json) use DDIM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/epic_realism/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/epic_realism/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.79375** on MLU590 and **0.76875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model epic_realism
```
