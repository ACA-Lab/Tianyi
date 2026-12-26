# Ghibli Kontext LoRA on MetaX C500

This Kontext adapter redraws a source image as a hand-painted illustration.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [adapter](https://huggingface.co/Kontext-Style/Ghibli_lora) from Hugging Face.

Example input · [portrait.jpg](../../../models/ghibli_kontext_lora/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ghibli_kontext_lora/run.sh \
  --image /workspace/tianyi/models/ghibli_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/result.png
```

The script resizes the input to 1024×1024. The BF16 pipeline uses 24 steps, guidance 3.5, adapter weight 1 and a CPU generator.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) scores the 50 fixed edits against the original photos and instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ghibli_kontext_lora
```
