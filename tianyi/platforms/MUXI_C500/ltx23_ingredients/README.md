# LTX-2.3 Ingredients on MetaX C500

[LTX-2.3 Ingredients](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients/tree/5e7a704da363fad353ba35d078f64e019b9a4d94)
uses a reference sheet to guide the characters, objects and setting in a
video with audio. The [A100 workflow](../../../models/ltx23_ingredients/workflow.json)
applies the Ingredients LoRA at strength 1 and the distilled LoRA at 0.5.
It generates 121 frames at 960 × 544 and 24 fps in eight steps with CFG 1.

## Inference

Follow the [C500 setup](../README.md#setup). Accept the Ingredients LoRA terms on Hugging Face
and set `HF_TOKEN` to a read token for that account. The first run downloads
the [weights](../../../models/ltx23_ingredients/config.json).

Example input · [reference.jpg](../../../models/ltx23_ingredients/reference.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_ingredients/run.sh \
  --image /workspace/tianyi/models/ltx23_ingredients/reference.jpg --seed 1107 \
  --prompt 'A wide shot of a brown bear holding a fish in a river.' \
  --output /outputs/ingredients.mp4
```

## Evaluation

The [evaluator](../../../../evaluation/ltx_ingredients/README.md) downloads
the author's reference sheet and prompt, generates one video with seed 1107
and scores six attributes across 13 frames with CLIP.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_MUXIC500 --model ltx23_ingredients
```
