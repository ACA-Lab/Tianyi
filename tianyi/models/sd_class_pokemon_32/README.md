# SD Class Pokémon 32

This unconditional DDPM samples 32 × 32 images using 1,000 steps and one CUDA random generator per image. On the A100 it generated batches of four. [Checkpoint](https://huggingface.co/JKSoon/sd-class-pokemon/tree/8ec4296c9bbff285f53c6ce684fe6edfadba7761)

```sh
bash tianyi/models/sd_class_pokemon_32/run.sh --seed 42 --count 4 --output-dir /outputs/sd_class_pokemon_32
python3 evaluation/clean_fid/evaluate.py --model sd_class_pokemon_32
```

Run `M000951-pokemon-distribution-20261108` compared 100 images from seeds 42–141 with the 151 first-generation Pokémon illustrations from PokeAPI. The reference images were composited onto white and resized to 64 × 64. CPU Clean-FID gave **253.49774735774895** and KID was **0.15572021496212118**. Overlap with the model's training data is unknown. [Evaluation](../../../evaluation/clean_fid/README.md)
