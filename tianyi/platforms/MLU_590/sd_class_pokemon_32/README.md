# SD Class Pokémon 32 on MLU590

SD Class Pokémon 32 is an unconditional DDPM for 32×32 Pokémon illustrations. It runs 1,000 FP32 sampling steps. The evaluation generates four images per batch on A100 and MLU590. [Checkpoint](https://huggingface.co/JKSoon/sd-class-pokemon/tree/8ec4296c9bbff285f53c6ce684fe6edfadba7761)

```bash
bash tianyi/platforms/MLU_590/sd_class_pokemon_32/run.sh --seed 42 --count 1 --output-dir /outputs/sd_class_pokemon_32
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model sd_class_pokemon_32
```

Clean-FID compares 100 generated images against 151 first-generation images from [PokeAPI official artwork](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/official-artwork). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
