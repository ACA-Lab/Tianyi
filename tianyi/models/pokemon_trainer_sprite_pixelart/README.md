# Pokémon Trainer Sprite Pixel Art

The A100 run applied Pokémon Trainer Sprite Pixel Art to SDXL Base 1.0 at the default LoRA scale. It used 512 × 512 output, FP16, Euler sampling, 50 steps, guidance 7.5 and a CPU noise generator. [Adapter](https://huggingface.co/sWizad/pokemon-trainer-sprite-pixelart/tree/3983303618ef72350cae6371239c43a21f14fc18)

```sh
bash tianyi/models/pokemon_trainer_sprite_pixelart/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pokemon_trainer_sprite_pixelart/bench.png
python3 evaluation/geneval/evaluate.py --model pokemon_trainer_sprite_pixelart
```

GenEval accepted 3/80 single-object images and 0/20 two-object images. The category mean was **0.01875**. [Evaluation](../../../evaluation/geneval)
