# SD PixelArt SpriteSheet Generator

This Stable Diffusion checkpoint turns text prompts into pixel-art sprite sheets. The A100 launcher downloads the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generates 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Onodofthenorth/SD_PixelArt_SpriteSheet_Generator/tree/8229c9b6e928103f0e657cfe6b14d902cb2101d6) · [Generation settings](config.json)

## Inference

```sh
bash tianyi/models/pixelart_spritesheet_generator/run.sh --prompt 'a pixel-art sprite sheet of a knight with a blue shield' --seed 42 --output /outputs/pixelart_spritesheet_generator/sample.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model pixelart_spritesheet_generator --full
```
