# General Remover Kontext LoRA on MetaX C500

General Remover erases a named object and fills in the background from the surrounding scene.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/starsfriday/Kontext-Remover-General-LoRA) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/general_remover_kontext_lora/run.sh \
  --image /outputs/input.jpg --prompt 'Remove the parked bicycle from the wall.' \
  --seed 42 --output /outputs/result.png
```

Describe what to remove without supplying a mask. Kontext chooses the dimensions automatically within a 1,048,576-pixel limit and runs 28 BF16 steps with guidance 2.5.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with automatic input sizing.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model general_remover_kontext_lora
```
