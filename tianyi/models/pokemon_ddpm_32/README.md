# Pokémon DDPM 32

Generate 32 × 32 images on one A100 with the original unconditional checkpoint and 1,000 DDPM steps. [Model](https://huggingface.co/schdoel/sd-class-Pokemon-32)

```sh
GPU_ID=0 bash tianyi/models/pokemon_ddpm_32/run.sh --seed 42 --output-dir /outputs/pokemon_ddpm_32
```

The archived cross-collection evaluation compared 100 generated images with 240 Pokémon HOME reference sprites. It reported FID **191.524630** and KID **0.07250556**. [Evaluation](../../../evaluation/pokemon_genix/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model pokemon_ddpm_32
```
