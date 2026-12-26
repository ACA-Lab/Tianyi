# Pokémon Trainer Sprite Pixel Art

[Pokémon Trainer Sprite Pixel Art](https://huggingface.co/sWizad/pokemon-trainer-sprite-pixelart)
is an SDXL LoRA for pixel art sprites. It uses SDXL Base 1.0 from ModelScope
and the adapter from Hugging Face at scale 1.0. The A100 generates
one 768 × 768 image per prompt in FP16 with 50 Euler steps and guidance 7.5.

## Inference

Run from the repository root. The seed controls the initial noise on CPU.
The diffusion pipeline runs on one A100.

```bash
bash tianyi/models/pokemon_trainer_sprite_pixelart/run.sh \
    --prompt 'a mountain guide with a green jacket and a backpack' \
    --seed 42 --output /outputs/pokemon_trainer_sprite_pixelart/guide.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts and seeds
42–594. The A100 generates and scores one image per prompt. The final
score averages the six category accuracies.

```bash
python3 evaluation/geneval/evaluate.py --model pokemon_trainer_sprite_pixelart --full
```
