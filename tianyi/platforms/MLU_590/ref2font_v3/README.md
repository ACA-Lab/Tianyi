# Ref2Font V3 on MLU590

[Ref2Font V3](https://huggingface.co/SnJake/Ref2Font/tree/bc517b3993f7345dc1057f29dadc38d8c5315376)
is a LoRA for [FLUX.2 Klein 9B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-9B/files?Revision=429fffab3014811a56c21359f408a155e0bda9e1).
It uses a sample of the letters `Aa` to draw 71 Latin characters in a 1280 × 1280 grid.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the base
model and LoRA. One MLU590 computes each layer in BF16 as its weights move
from CPU memory. Both platforms use 25 steps and a CPU seed. The distilled
pipeline ignores the requested guidance scale of 2.5.

Example input · [Aa.png](../../../models/ref2font_v3/Aa.png)

```bash
bash tianyi/platforms/MLU_590/ref2font_v3/run.sh \
  --image /workspace/tianyi/models/ref2font_v3/Aa.png --seed 42 \
  --output /outputs/atlas.png
```

## Evaluation

```bash
python3 evaluation/ref2font_atlas/evaluate_MLU590.py --model ref2font_v3
```

The [atlas evaluation](../../../../evaluation/ref2font_atlas/) downloads three
OFL fonts and renders the reference images. It compares the generated and
reference glyph masks in each grid cell. The archived mean IoU over 213 glyphs
was 0.09295. Per-glyph results go to `outputs/ref2font_v3/atlas-mlu590/metrics.json`.
