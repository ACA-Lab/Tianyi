# StickersRedmond on MetaX C500

[StickersRedmond](https://huggingface.co/artificialguybr/StickersRedmond) is an SDXL LoRA for generating sticker illustrations from text. Both platforms load `StickersRedmond.safetensors` at scale 1.0 and use the [same FP16 settings](../../../models/stickers_redmond/config.json) for 512 × 512 images, 20 Euler steps and guidance 5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [SDXL base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/stickers_redmond/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/stickers_redmond.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts unchanged with seeds 42–141. It measures object and count accuracy without adding a style trigger.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model stickers_redmond
```
