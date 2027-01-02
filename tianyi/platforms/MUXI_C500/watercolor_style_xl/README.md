# Watercolor Style SDXL LoRA on MetaX C500

This LoRA gives SDXL images a watercolor style. Both platforms apply the adapter at strength 1, use the same CPU seed and run 50 Euler steps with guidance 7.5 at 512 × 512. The denoiser and text encoders use FP16, and the VAE decodes in FP32. The first run downloads the pinned base and adapter. [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c) · [Watercolor adapter](https://huggingface.co/ostris/watercolor_style_lora_sdxl/tree/0b65af0ac64347c8a35b82b4695ef5eadeffd5d7)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../README.md#setup)

```sh
bash tianyi/platforms/MUXI_C500/watercolor_style_xl/run.sh \
  --prompt "a quiet harbor at sunrise" --seed 42 --output /outputs/harbor.png
```

C500 tiles the CLIP-G and UNet projections in FP16 and reuses the [A100 loader](../../../models/watercolor_style_xl/infer.py) for FP32 decoding.

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model watercolor_style_xl
```

Use the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md) and CPU seeds 42–141.
