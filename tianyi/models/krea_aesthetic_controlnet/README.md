# KREA Aesthetic ControlNet

All 100 prompts used one control image. The runner resized KREA's released logo photograph to 768 × 768 and applied Canny thresholds of 100 and 200. It ran the released SD2.1 ControlNet in FP16 with 20 Euler ancestral steps, guidance scale 4 and conditioning scale 1. The score measures prompt agreement under this fixed edge map. [Model release](https://huggingface.co/krea/aesthetic-controlnet/tree/ed3b66ba613da7d04ac0f86eb1f313564ba68d70) · [Generation settings](config.json)

```bash
bash tianyi/models/krea_aesthetic_controlnet/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_aesthetic_controlnet/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.46875**, with 43 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model krea_aesthetic_controlnet
```
