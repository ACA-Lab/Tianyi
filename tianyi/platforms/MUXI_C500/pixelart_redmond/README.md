# PixelArtRedmond on MetaX C500

[PixelArtRedmond](https://huggingface.co/artificialguybr/PixelArtRedmond) is an SDXL LoRA for generating pixel art from text. Both platforms load `PixelArtRedmond-Lite64.safetensors` at scale 1.0 and use the [same FP16 settings](../../../models/pixelart_redmond/config.json) for 512 × 512 images, 20 Euler steps and guidance 5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [SDXL base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/pixelart_redmond/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/pixelart_redmond.png
```

C500 pads the attention value heads for the FP16 matrix product, then removes the extra columns before the output projection. The LoRA stays active throughout denoising.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts unchanged with seeds 42–141. It measures object and count accuracy without adding a style trigger.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixelart_redmond
```
