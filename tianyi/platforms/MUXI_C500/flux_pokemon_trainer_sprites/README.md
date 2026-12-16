# Pokémon Trainer Sprites Pixel Art FLUX on MetaX C500

This [LoRA](https://huggingface.co/sWizad/pokemon-trainer-sprites-pixelart-flux) gives [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) a pixel-art sprite style. The shared C500 image downloads both checkpoints on first use.

## Inference

Run from the repository root with the render node for your allocated card.

~~~sh
bash tianyi/platforms/MUXI_C500/flux_pokemon_trainer_sprites/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
~~~

The [A100 settings](../../../models/flux_pokemon_trainer_sprites/config.json) use 1024 × 1024 pixels, 28 steps, guidance 3.5, LoRA scale 1.0 and a CPU generator. The pipeline runs in FP16. Three full-resolution VAE GroupNorm layers compute in FP32 to avoid variance overflow and return FP16 activations.

## Evaluation

Run [GenEval](../../../../evaluation/geneval/README.md) on the first 100 prompts with seeds 42–141.

~~~sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_pokemon_trainer_sprites
~~~

Both platforms matched 3 of 80 single-object prompts and 0 of 20 two-object prompts. The mean category accuracy was 0.01875.
