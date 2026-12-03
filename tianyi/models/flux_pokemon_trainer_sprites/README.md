# Pokémon Trainer Sprites Pixel Art FLUX

Apply the adapter to FLUX.1-dev in FP16 on the GPU on one A100. The archived run used 1024 × 1024 pixels, 28 steps, guidance 3.5 and a CPU generator. [Adapter](https://huggingface.co/sWizad/pokemon-trainer-sprites-pixelart-flux/tree/e48ccabd7d42a7903ddaf867d6359f12420fa33f) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_pokemon_trainer_sprites/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_pokemon_trainer_sprites/bench.png
```

The official detector accepted 3/80 single-object and 0/20 two-object images. The mean category accuracy for the archived 100 prompts was **0.01875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_pokemon_trainer_sprites
```
