# SD Class Pokémon 64 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/hangjoni/sd-class-pokemon-64) and [A100 settings](../../../models/sd_class_pokemon_64/config.json).

```bash
bash tianyi/platforms/Ascend_910B/sd_class_pokemon_64/run.sh --seed 42 --output-dir /outputs/sd_class_pokemon_64
```

Evaluate seeds 42–141 against the first 151 [Pokémon illustrations](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/official-artwork) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model sd_class_pokemon_64
```
