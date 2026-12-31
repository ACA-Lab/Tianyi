# SD Class Pokémon 32 on Ascend 910B

Generate a 32 × 32 image with [SD Class Pokémon](https://huggingface.co/JKSoon/sd-class-pokemon) in 1,000 FP32 steps.

```bash
bash tianyi/platforms/Ascend_910B/sd_class_pokemon_32/run.sh --seed 42 --output-dir /outputs/sd_class_pokemon_32
```

Generate four images at a time for seeds 42–141. Compute Clean-FID and KID on CPU against the first 151 [Pokémon illustrations](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/official-artwork).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model sd_class_pokemon_32
```
