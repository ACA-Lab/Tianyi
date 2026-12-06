# TerDiT 600M on MLU590

TerDiT 600M is a ternary diffusion transformer for ImageNet class-conditioned generation. It produces 256 × 256 images using 50 diffusion steps and the EMA VAE.

## Inference

Pass one or more ImageNet class indices to `--class-labels`. The example writes one PNG under `outputs/terdit/`.

```sh
tianyi/platforms/MLU_590/terdit_600m/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/terdit
```

## Evaluation

The evaluator compares one generated image per class with 100 fixed ImageNet validation images. It saves FID and KID in `outputs/terdit_600m/imagenet100-mlu590/metrics.json`.

```sh
python3 evaluation/imagenet100/evaluate_MLU590.py --model terdit_600m
```
