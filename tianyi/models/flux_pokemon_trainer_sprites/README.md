# Trainer Sprites for FLUX

This LoRA draws pixel-art trainer sprites. It runs at strength 1.0 without
merging the adapter into the base weights. Describe the outfit and pose
in the prompt.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/sWizad/pokemon-trainer-sprites-pixelart-flux/tree/e48ccabd7d42a7903ddaf867d6359f12420fa33f)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 28 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/flux_pokemon_trainer_sprites/run.sh \
    --prompt 'a hiker with a red backpack holding a walking stick' --seed 42 --output /outputs/flux_pokemon_trainer_sprites.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141 with a CPU generator. For the paired comparison, add `--generate-only`
and score both image sets with the same MLU590 detector. On the MLU_590
branch, pass `--score-only outputs/flux_pokemon_trainer_sprites/geneval100` to
`python3 evaluation/geneval/evaluate_MLU590.py --model flux_pokemon_trainer_sprites`.

```bash
python3 evaluation/geneval/evaluate.py --model flux_pokemon_trainer_sprites
```
