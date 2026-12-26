# Light Fix Kontext LoRA on MetaX C500

Light Fix adjusts the lighting of a pasted subject to match its surroundings.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/gokaygokay/Light-Fix-Kontext-Dev-LoRA) from Hugging Face.

Example input · [portrait.jpg](../../../models/light_fix_kontext_lora/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/light_fix_kontext_lora/run.sh \
  --image /workspace/tianyi/models/light_fix_kontext_lora/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/result.png
```

The adapter adds its trigger phrase to the instruction. The BF16 pipeline fits the image to 512×512 and runs 20 steps with guidance 3.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits for instruction following, preservation and image quality.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model light_fix_kontext_lora
```
