# SvenN SDXL Emoji on MetaX C500

[SvenN SDXL Emoji](https://huggingface.co/SvenN/sdxl-emoji) is a UNet LoRA
for generating emoji with SDXL Base 1.0. The FP16 pipeline uses the adapter
at strength 0.8, 50 Euler steps and guidance 7.5 at 512 × 512.

## Inference

[Build the shared image](../README.md#setup) and set `MUXI_RENDER_DEVICE`
to your card's render node. The launcher downloads [SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/svenn_sdxl_emoji/run.sh \
  --prompt 'a smiling sun' --seed 42 --output /outputs/sun.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores one image for each
of the first 100 prompts with CPU seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svenn_sdxl_emoji
```
