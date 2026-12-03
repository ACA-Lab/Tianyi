# SD Class Pokémon 64

This unconditional DDPM samples images in FP32 with 1,000 denoising steps and a per-image CUDA generator. The A100 run sampled 100 native 64 × 64 images one at a time. [Checkpoint](https://huggingface.co/hangjoni/sd-class-pokemon-64/tree/eddd90454447dfe3fa438f14ad1e4f440d4b9900)

```sh
bash tianyi/models/sd_class_pokemon_64/run.sh --seed 42 --output-dir /outputs/sd_class_pokemon_64
python3 evaluation/clean_fid/evaluate.py --model sd_class_pokemon_64
```

Seeds 42–141 were compared with the first 151 official Pokémon illustrations, composited onto white and resized to 64 × 64. Clean-FID was **196.076978** and polynomial KID was **0.104879**. [Evaluation](../../../evaluation/clean_fid/README.md)
