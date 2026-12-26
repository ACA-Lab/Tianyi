# Wojak Kontext LoRA on MetaX C500

The Wojak LoRA turns a photo into a simple line drawing with exaggerated facial expressions.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads [FLUX.1 Kontext](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev)
from ModelScope and the [Wojak adapter](https://huggingface.co/fal/Wojak-Kontext-Dev-LoRA) from Hugging Face.

Example input · [portrait.jpg](../../../models/wojak_kontext_lora/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wojak_kontext_lora/run.sh \
  --image /workspace/tianyi/models/wojak_kontext_lora/portrait.jpg \
  --prompt 'Keep the expression and the pose.' \
  --seed 42 --output /outputs/result.png
```

The script adds the style prefix and fits the source to 512×512 with Lanczos.
The BF16 pipeline uses 20 steps, guidance 3.5 and model CPU offload.
The launcher selects the A100-compatible random number generator on C500.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 edits and seeds 42 through 91. The judge sees the original photo and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model wojak_kontext_lora
```
