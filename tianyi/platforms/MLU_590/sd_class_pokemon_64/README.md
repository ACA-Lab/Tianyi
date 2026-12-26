# SD Class Pokémon 64 on MLU590

SD Class Pokémon 64 is an unconditional DDPM for 64×64 Pokémon illustrations. Both platforms use FP32 and a 1,000-step DDPM schedule. [Checkpoint](https://huggingface.co/hangjoni/sd-class-pokemon-64/tree/eddd90454447dfe3fa438f14ad1e4f440d4b9900)

```bash
bash tianyi/platforms/MLU_590/sd_class_pokemon_64/run.sh --seed 42 --count 1 --output-dir /outputs/sd_class_pokemon_64
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model sd_class_pokemon_64
```

Clean-FID compares 100 generated images against 151 first-generation images from [PokeAPI official artwork](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/official-artwork). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
