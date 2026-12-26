# Trainer Sprites for FLUX on MLU590

This LoRA draws pixel-art trainer sprites. It runs at strength 1.0 without
merging the adapter into the base weights. Describe the outfit and pose
in the prompt.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/sWizad/pokemon-trainer-sprites-pixelart-flux/tree/e48ccabd7d42a7903ddaf867d6359f12420fa33f)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 28 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/flux_pokemon_trainer_sprites/run.sh \
    --prompt 'a hiker with a red backpack holding a walking stick' --seed 42 --output /outputs/flux_pokemon_trainer_sprites.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_pokemon_trainer_sprites
```
