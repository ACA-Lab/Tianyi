# KREA Aesthetic ControlNet

KREA Aesthetic ControlNet guides image generation with a fixed edge map. The runner applies Canny thresholds of 100 and 200 to the original 1024 × 1024 `krea.jpg`. ControlNet resizes the edge map to 768 × 768. It runs the released SD2.1 ControlNet in FP16 with 20 Euler ancestral steps, guidance scale 4 and conditioning scale 1. [Model release](https://huggingface.co/krea/aesthetic-controlnet/tree/ed3b66ba613da7d04ac0f86eb1f313564ba68d70) · [Generation settings](config.json)

## Inference

```bash
bash tianyi/models/krea_aesthetic_controlnet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_aesthetic_controlnet/bench.png
```

## GenEval

Run all 553 prompts with the same Canny map and seeds 42–594.

```bash
python3 evaluation/geneval/evaluate.py --model krea_aesthetic_controlnet --full
```
