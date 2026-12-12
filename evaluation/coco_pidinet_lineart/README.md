# COCO lineart evaluation

This benchmark measures how closely a generated image follows its input
lines. The [first 100 GenEval prompts](https://github.com/djghosh13/geneval)
are paired with [COCO val2014](https://cocodataset.org/#download) photographs.
The [fixture list](../geneval/coco_val2014.jsonl) records the image IDs and
crop boxes for the seven two-image composites. Preparation downloads the
photos and the [PiDiNet checkpoint](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96).

## A100

Run from the repository root. The evaluator saves `conditions/` and
`requests.jsonl` under `outputs/promeai_flux_lineart_controlnet/coco_pidinet100/`.

```sh
GPU_ID=0 python3 -m evaluation.coco_pidinet_lineart.evaluate
```

## MetaX C500

Build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE`. For a paired comparison, copy `conditions/` and
`requests.jsonl` from the A100 run to the same relative directory on C500.

```sh
python3 -m evaluation.coco_pidinet_lineart.evaluate_MUXIC500 \
  --model promeai_flux_lineart_controlnet --reuse-conditions
```

Omit `--reuse-conditions` to prepare the inputs locally. The [C500 runner](../../tianyi/platforms/MUXI_C500/promeai_flux_lineart_controlnet/README.md)
uses seeds 42–141. PiDiNet extracts edges at resolution 1024 with filtering
enabled. The scorer matches edges within a Euclidean distance of eight pixels
and writes per-image precision, recall, F1 and mean F1 to `metrics.json`.
The paired runs scored 0.891406 on A100 and 0.892894 on C500.
