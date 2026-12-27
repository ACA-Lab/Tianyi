# Meissonic

The first run downloads [Meissonic](https://huggingface.co/MeissonFlow/Meissonic)
and the [LAION ViT-H/14 text encoder](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K).
The 512 × 512 preset uses 50 masking steps, guidance 7.5 and a CPU generator.

```bash
tianyi/platforms/Ascend_910B/meissonic/run.sh \
    --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model meissonic
```
