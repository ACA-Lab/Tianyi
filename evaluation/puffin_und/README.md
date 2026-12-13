# Puffin-Und camera angles

The benchmark downloads the first three images in filename order and
their camera labels from [Puffin-4M](https://huggingface.co/datasets/KangLiao/Puffin-4M/tree/5b947ce126d7fea59b46213f1b2730639521f769/benchmark/Puffin-Und).
Both platforms use seed 42 and the same camera prompt. The primary metric
is mean absolute roll error in degrees. Lower is better. Pitch and vertical
field of view errors are also reported.

## MetaX C500

Follow the [Puffin setup](../../tianyi/platforms/MUXI_C500/puffin/README.md)
and run from the repository root.

```bash
python3 -m evaluation.puffin_und.evaluate_MUXIC500
```

See `outputs/puffin/puffin_und_muxic500/predictions.json` for the model
responses and `metrics.json` in that directory for per-image and mean errors.

## A100

```bash
python3 -m evaluation.puffin_und.evaluate
```
