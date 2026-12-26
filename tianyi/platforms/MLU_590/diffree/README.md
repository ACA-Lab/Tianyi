# Diffree on MLU590

[Diffree](https://huggingface.co/LiruiZhao/Diffree/tree/aed47117a0d6a236f341f6ba083f651585ca56f5) predicts where to insert the requested object, then blends the edit into the original photo. Its Euler ancestral sampler runs 100 steps with text guidance 7.5 and image guidance 1.5.

## Inference

Run from the repository root. The launcher downloads the weights on first use.

Example input · [castle.jpg](../../../models/diffree/castle.jpg)

```bash
tianyi/platforms/MLU_590/diffree/run.sh \
  --image /workspace/tianyi/models/diffree/castle.jpg \
  --prompt 'add a stop sign' \
  --seed 42 --output /outputs/diffree/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The 50 instructions include edits beyond object insertion.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model diffree
```

The normalized Judge score was **0.542** on MLU590 and **0.518** on A100.
See `outputs/diffree/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
