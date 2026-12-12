# NVIDIA Qwen-Image-Flash on MetaX C500

Qwen-Image-Flash generates a 1024 × 1024 image from a text prompt in four
denoising steps. It uses the [A100 configuration](../../../models/qwen_image_flash/config.json)
with true CFG 1 and a seeded generator on the card. The transformer, text
encoder and VAE run in BF16 with sequential CPU offload.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads
the [checkpoint](https://huggingface.co/nvidia/Qwen-Image-Flash/tree/eafac15f6140e6dd9c6031217d658ac10bfb604b)
from Hugging Face. Allow about 58 GB of host memory for the weights.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_flash/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the same 100 prompts and
seeds 42–141 as A100. Both runs scored **0.99375**.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_flash
```
