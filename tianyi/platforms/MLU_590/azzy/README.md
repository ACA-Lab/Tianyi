# Azzy on MLU590

[Azzy](https://huggingface.co/jefsnacker/azzy/tree/d4d5120bf3730eeefbb2466bd38673174bc9bd94) is a Stable Diffusion 2.x text-to-image model. The launcher loads the Hugging Face checkpoint with its CLIP text encoder and PNDM scheduler.

## Inference

One MLU590 generates a 512 × 512 image in FP16. The [A100 and MLU settings](../../../models/azzy/config.json) use PNDM with 50 steps, guidance 7.5 and a seeded CPU generator.

```bash
bash tianyi/platforms/MLU_590/azzy/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/azzy/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.67500** on MLU590 and **0.65000** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model azzy
```
