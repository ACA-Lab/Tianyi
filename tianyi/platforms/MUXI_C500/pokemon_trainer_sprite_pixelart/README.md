# Trainer Sprite Pixel Art on MetaX C500

This [SDXL LoRA](https://huggingface.co/sWizad/pokemon-trainer-sprite-pixelart/tree/3983303618ef72350cae6371239c43a21f14fc18)
turns a text description into a 768 × 768 pixel-art sprite. It uses the adapter
at scale 1 with 50 Euler steps, guidance 7.5 and a CPU noise generator.

## Inference

Build the [shared C500 image](../README.md#setup) and select one card.
The first run downloads SDXL Base 1.0 from ModelScope and the LoRA from
Hugging Face. Describe the outfit and pose without a trigger word.

```bash
bash tianyi/platforms/MUXI_C500/pokemon_trainer_sprite_pixelart/run.sh \
    --prompt 'a mountain guide with a green jacket and a backpack' \
    --seed 42 --output /outputs/guide.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one image
per prompt using CPU seeds 42–594 and averages accuracy over six categories.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pokemon_trainer_sprite_pixelart --full
```
