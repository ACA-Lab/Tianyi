# LTX-2.3 Ingredients on Ascend 910B

Save a reference sheet as `outputs/reference.jpg`. The runner downloads the [LoRA](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients) and [base weights](../../../models/ltx23_ingredients/config.json) and generates 121 frames at 960 × 544, 24 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_ingredients/run.sh --image /outputs/reference.jpg \
  --prompt 'A wide shot of a brown bear holding a fish in a river.' \
  --seed 1107 --output /outputs/ingredients.mp4
```

Measure the CLIP margin on the [author example](../../../../evaluation/ltx_ingredients/). The evaluator downloads the reference sheet.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_ascend910b --variant ingredients
```
