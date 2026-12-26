# MagicQuill on MLU590

[MagicQuill](https://huggingface.co/LiuZichen/MagicQuill-models/tree/2d6d8782f1277902ce910c0189d82baee40cab6c) uses BrushNet and ControlNet to edit the area marked in white on a mask. It resizes the source and mask to 512 × 512 and runs 20 Euler ancestral steps with the Karras schedule at CFG 5.

## Inference

Run from the repository root. The launcher downloads the weights on first use.

Example inputs · [castle-mask.png](../../../models/magicquill/castle-mask.png) · [castle.jpg](../../../models/magicquill/castle.jpg)

```bash
tianyi/platforms/MLU_590/magicquill/run.sh \
  --image /workspace/tianyi/models/magicquill/castle.jpg \
  --mask /workspace/tianyi/models/magicquill/castle-mask.png \
  --prompt 'Add a red umbrella' \
  --seed 42 --output /outputs/magicquill/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The benchmark omits `--mask`. The runner draws the same ellipse on every image, bounded by (165, 90) and (355, 310).

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model magicquill
```

The normalized Judge score was **0.494** on MLU590 and **0.474** on A100.
See `outputs/magicquill/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
