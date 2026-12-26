# iOS Emoji Kontext LoRA on MetaX C500

This LoRA turns the subject of a photo into a rounded, shaded emoji.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/starsfriday/Kontext-Emoji-LoRA) from Hugging Face.

Example input · [portrait.jpg](../../../models/ios_emoji_kontext_lora/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ios_emoji_kontext_lora/run.sh \
  --image /workspace/tianyi/models/ios_emoji_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/result.png
```

The script adds the style instruction and passes the full RGB image to FLUX.1 Kontext. The BF16 pipeline uses 20 steps and guidance 3.5 at 512×512.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) compares each of the 50 edits with its source image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ios_emoji_kontext_lora
```
