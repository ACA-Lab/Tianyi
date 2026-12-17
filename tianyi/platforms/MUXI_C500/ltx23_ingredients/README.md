# LTX-2.3 Ingredients on MetaX C500

[LTX-2.3 Ingredients](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients)
uses a reference sheet to guide the characters, objects and setting in a
video with audio. The [A100 workflow](../../../models/ltx23_ingredients/workflow.json)
applies the Ingredients LoRA at strength 1 and the distilled LoRA at 0.5.
It generates 121 frames at 960 × 544 and 24 fps in eight steps with CFG 1.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Place your reference
sheet at `outputs/reference.jpg`. The runner downloads the
[weights](../../../models/ltx23_ingredients/config.json) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_ingredients/run.sh \
  --image /outputs/reference.jpg --seed 1107 \
  --prompt "A wide shot of the hiker walking beside the yak." \
  --output /outputs/ingredients.mp4
```

## Evaluation

The [evaluator](../../../../evaluation/ltx_ingredients/README.md) downloads
the author's reference sheet and prompt, generates one video with seed 1107
and scores six attributes across 13 frames with CLIP.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_MUXIC500 --model ltx23_ingredients
```
