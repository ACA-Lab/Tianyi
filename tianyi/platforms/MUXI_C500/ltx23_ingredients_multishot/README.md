# LTX-2.3 Ingredients Multishot on MetaX C500

[Ingredients Multishot](https://huggingface.co/linoyts/ltx2.3-ic-lora-ingredients-multishot)
uses a reference sheet to keep subjects consistent across shots. The
[workflow](../../../models/ltx23_ingredients_multishot/workflow.json) generates
97 frames at 768 × 512 and 25 fps with audio. It uses Euler sampling for
30 steps with CFG 4 and applies the multishot LoRA at strength 1.

## Inference

The first Gemma layer uses the A100 reciprocal square root table for the
positive prompt. Follow the [AiM export instructions](../aim_base/README.md#inference)
and copy just `aim-rsqrt.npy` to `outputs/` on the C500 host.

Set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the [model weights](../../../models/ltx23_ingredients_multishot/config.json)
from Hugging Face.

Example input · [reference.jpg](../../../models/ltx23_ingredients_multishot/reference.jpg)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/ltx23_ingredients_multishot/run.sh \
  --image /workspace/tianyi/models/ltx23_ingredients_multishot/reference.jpg \
  --seed 1154 \
  --prompt 'A close-up of a brown bear holding a fish, then cut to a wide shot of the river.' \
  --output /outputs/multishot.mp4
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. The [multishot evaluation](../../../../evaluation/ltx_ingredients/README.md)
downloads the six-panel reference sheet, generates one video and scores
six visual attributes with CLIP.

```sh
python3 -m evaluation.ltx_ingredients.evaluate_MUXIC500 --model ltx23_ingredients_multishot
```
