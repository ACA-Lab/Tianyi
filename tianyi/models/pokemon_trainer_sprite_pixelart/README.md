# Pokémon Trainer Sprite Pixel Art

[Pokémon Trainer Sprite Pixel Art](https://huggingface.co/sWizad/pokemon-trainer-sprite-pixelart)
is an SDXL LoRA for pixel art sprites. It uses SDXL Base 1.0 from ModelScope
and the adapter from Hugging Face at its default weight. The A100 generates
one 768 × 768 image per prompt in FP16 with 50 Euler steps and guidance 7.5.

## Inference

Run from the repository root. The seed controls the initial noise on CPU.
The diffusion pipeline runs on one A100.

```bash
bash tianyi/models/pokemon_trainer_sprite_pixelart/run.sh --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/pokemon_trainer_sprite_pixelart/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) generates one image for each of
the first 100 prompts with seeds 42–141. The detector runs on CPU.

```bash
python3 evaluation/geneval/evaluate.py --model pokemon_trainer_sprite_pixelart
```
