# LTX-2.3 Dual Character on MLU590

[Dual Character](https://huggingface.co/SyFeee/LTX2.3-Dual-Character-en/tree/23ed3c5f3ea6271ef0eebc4379dfd81931f5505f)
is an image-to-video adapter for LTX-2.3. It uses a reference image and a text
prompt to generate a short clip with sound. The [shared workflow](../../../models/ltx23_dual_character/workflow.json)
sets the first-frame strength to 0.9 and the LoRA strength to 0.8.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Run from the repository root.
The launcher fetches the [checkpoint, text encoder and LoRA](../../../models/ltx23_dual_character/config.json)
from Hugging Face on first use.

Example input · [bear.jpg](../../../models/ltx23_dual_character/bear.jpg)

```sh
bash tianyi/platforms/MLU_590/ltx23_dual_character/run.sh \
  --image /workspace/tianyi/models/ltx23_dual_character/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/ltx23_dual_character/sample.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 reference images
and generates 33 frames per clip at 960 × 544 and 24 fps. The score averages
ten video metrics. The references have no labels for individual characters.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_dual_character
```
