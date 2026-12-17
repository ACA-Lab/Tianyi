# LTX Ingredients evaluation

## Single video

The [author example](fixture.json) uses one reference sheet and seed 1107.
The evaluator downloads the image and prompt from Lightricks and generates
121 frames at 24 fps. For each of six attributes it subtracts the highest
negative CLIP cosine from the highest positive cosine over every tenth frame
from 0 through 120. The score is the mean of the six margins.

### A100

```sh
python3 -m evaluation.ltx_ingredients.evaluate --variant ingredients
```

### MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/ltx23_ingredients/README.md#inference)
to build the shared image and select a card.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_MUXIC500 --model ltx23_ingredients
```

The mean margin for this example was **0.072670** on C500 and **0.075369**
on A100. Each run writes `generated.mp4` and `metrics.json` to
`outputs/ltx23_ingredients/author/`. Use `--output-dir` to keep both runs.

## Multishot

The [multishot example](multishot.json) pairs a six-panel reference sheet
from Lightricks with a two-shot prompt and seed 1154. The evaluator samples
13 frames from one video. For each of six attributes it subtracts the best
negative CLIP similarity from the best positive similarity, then averages
the six margins. It reports cut timing separately.

### A100

```sh
python3 -m evaluation.ltx_ingredients.evaluate --variant multishot
```

### MetaX C500

Follow the [inference setup](../../tianyi/platforms/MUXI_C500/ltx23_ingredients_multishot/README.md#inference)
and keep `TIANYI_ASSET_DIR` set. The evaluator uses the same reference sheet,
prompt and CPU CLIP scorer as A100.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_MUXIC500 --model ltx23_ingredients_multishot
```

The mean CLIP margin was **0.042501** on C500 and **0.042011** on A100.
The video and `metrics.json` are in `outputs/ltx23_ingredients_multishot/author/`.
