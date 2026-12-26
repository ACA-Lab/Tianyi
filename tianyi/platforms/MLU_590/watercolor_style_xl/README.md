# Watercolor Style SDXL LoRA on MLU590

Watercolor Style adds watercolor rendering to SDXL Base 1.0 without a trigger word. The benchmark uses the original LoRA at scale 1.0 with the A100 settings of 512 × 512, 50 Euler steps and guidance 7.5. The MLU590 entry preserves the FP16 GroupNorm rounding used by the adapted UNet. [Model card](https://huggingface.co/ostris/watercolor_style_lora_sdxl/tree/0b65af0ac64347c8a35b82b4695ef5eadeffd5d7)

## Inference

```sh
tianyi/platforms/MLU_590/watercolor_style_xl/run.sh \
    --prompt 'a bench in a garden' --seed 42 --output /outputs/watercolor.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model watercolor_style_xl
```
