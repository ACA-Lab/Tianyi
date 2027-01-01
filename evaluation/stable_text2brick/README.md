# BrickGPT on StableText2Brick

The evaluation takes the first 25 captions from the frozen 250-caption sample of the [public test split](https://huggingface.co/datasets/AvaLovelace/StableText2Brick/tree/fd4c7b12cf925325665b7d1117615a18f1296b7a/data). It records whether each structure fits the build area, has no collisions or floating bricks, and passes the author's connectivity check. The archived connectivity and structure-validity rates were both **1.0**. Connectivity is a proxy for stability.

```sh
bash scripts/run_a100.sh a100-cu124-brickgpt python -m evaluation.stable_text2brick.evaluate
```

On MetaX C500, use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.stable_text2brick.evaluate_MUXIC500
```

## Read the primary score

All three devices write the connectivity rate to `value` in `metrics.json`. A valid
structure can still have disconnected components. The auxiliary field
`valid_structure_rate` only checks structural validity. To verify the primary
score against all 25 `connected` decisions, run the following command with the
metrics file from the device being evaluated.

```sh
python3 -m evaluation.stable_text2brick.score /path/to/metrics.json
```
