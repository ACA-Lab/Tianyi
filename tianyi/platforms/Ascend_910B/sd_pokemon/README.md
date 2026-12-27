# Stable Diffusion Pokémon on Ascend 910B

The runner downloads [Stable Diffusion Pokémon](https://huggingface.co/lambda/sd-pokemon-diffusers) and uses the [A100 sampling settings](../../../models/sd_pokemon/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_pokemon/run.sh --prompt 'A small green creature with leaves for wings' --seed 42 --output /outputs/sd_pokemon.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sd_pokemon
```
