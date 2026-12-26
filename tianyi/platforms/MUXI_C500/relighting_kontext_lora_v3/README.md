# Relighting Kontext LoRA v3 on MetaX C500

Relighting changes the direction and color of the light in a photo while keeping the subject in place.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/kontext-community/relighting-kontext-dev-lora-v3) from Hugging Face.

Example input · [portrait.jpg](../../../models/relighting_kontext_lora_v3/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/relighting_kontext_lora_v3/run.sh \
  --image /workspace/tianyi/models/relighting_kontext_lora_v3/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline uses a 512×512 center crop, 20 steps and guidance 3.5. A generator on the C500 supplies the noise.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the 50 fixed edits against the original photos and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model relighting_kontext_lora_v3
```
