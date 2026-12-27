# LTX-2.3 Ingredients Multishot on Ascend 910B

Save a reference sheet as `outputs/reference.jpg`. The runner downloads the [LoRA](https://huggingface.co/linoyts/ltx2.3-ic-lora-ingredients-multishot) and [base weights](../../../models/ltx23_ingredients_multishot/config.json) and generates 97 frames at 768 × 512, 25 fps.

```sh
bash tianyi/platforms/Ascend_910B/ltx23_ingredients_multishot/run.sh --image /outputs/reference.jpg \
  --prompt 'A close-up of a brown bear holding a fish, then cut to a wide shot of the river.' \
  --seed 1154 --output /outputs/multishot.mp4
```

Measure the CLIP margin on the [author example](../../../../evaluation/ltx_ingredients/). The evaluator downloads the reference sheet.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_ascend910b --variant multishot
```
