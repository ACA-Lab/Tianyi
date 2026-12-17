# Syn-dragonsMY on MLU590

[Syn-dragonsMY](https://huggingface.co/Finisha-LLM/Syn-dragonsMY/tree/7536a6572aa4c5bb3ce0d5e19c6d498ce59d7e2f) generates a 64 × 64 dragon egg from a shape, an RGB color and a seed. The CPU draws the same 32 latent values as the reference implementation. The VAE decoder runs in FP32 on MLU590 with TF32 disabled.

## Inference

Choose `round` or `oval` and a six-digit hex color. The first run downloads the checkpoint.

```bash
bash tianyi/platforms/MLU_590/syn_dragons_my/run.sh --shape oval --color '#C15427' --seed 42 --output /outputs/egg.png
```

## Evaluation

The [control test](../../../../evaluation/syn_dragons_control/README.md) uses 50 colors for each shape. It estimates the shape from the bounding box and compares the median body color with the requested RGB value. Both the CPU reference and MLU590 scored 50% shape accuracy and 60.8433 mean absolute color error on a 0–255 scale.

```bash
python3 evaluation/syn_dragons_control/evaluate_MLU590.py --model syn_dragons_my
```
