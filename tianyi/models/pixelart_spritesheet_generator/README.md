# SD PixelArt SpriteSheet Generator

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Onodofthenorth/SD_PixelArt_SpriteSheet_Generator/tree/8229c9b6e928103f0e657cfe6b14d902cb2101d6) · [Generation settings](config.json)

```bash
bash tianyi/models/pixelart_spritesheet_generator/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixelart_spritesheet_generator/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.35**, with 48 of 80 single-object prompts and 2 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pixelart_spritesheet_generator
```
