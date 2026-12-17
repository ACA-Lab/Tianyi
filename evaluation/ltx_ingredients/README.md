# LTX Ingredients multishot evaluation

The [multishot example](multishot.json) pairs a six-panel reference sheet
from Lightricks with a two-shot prompt and seed 1154. The evaluator samples
13 frames from one video. For each of six attributes it subtracts the best
negative CLIP similarity from the best positive similarity, then averages
the six margins. It reports cut timing separately.

## A100

```sh
python3 -m evaluation.ltx_ingredients.evaluate --variant multishot
```

## MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/ltx23_ingredients_multishot/README.md#inference)
and keep `TIANYI_ASSET_DIR` set. The evaluator uses the same reference sheet,
prompt and CPU CLIP scorer as A100.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_MUXIC500 --model ltx23_ingredients_multishot
```

The mean CLIP margin was **0.042501** on C500 and **0.042011** on A100.
The video and `metrics.json` are in `outputs/ltx23_ingredients_multishot/author/`.
