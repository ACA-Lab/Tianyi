# Trainer Sprite Pixel Art on MLU590

This SDXL LoRA draws a full-body trainer as a pixel-art sprite. Describe the
clothing, pose and accessories without a trigger word.

## Inference

From the repository root, run the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads the [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
and the [LoRA](https://huggingface.co/sWizad/pokemon-trainer-sprite-pixelart/tree/3983303618ef72350cae6371239c43a21f14fc18).
It generates a 768 × 768 image with 50 Euler steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/pokemon_trainer_sprite_pixelart/run.sh \
    --prompt 'a mountain guide with a green jacket and a backpack' --seed 42 --output /outputs/pokemon_trainer_sprite_pixelart.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and seeds 42–141. The MLU generates one image per prompt. The CPU scores
the images in the same container image.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pokemon_trainer_sprite_pixelart
```
