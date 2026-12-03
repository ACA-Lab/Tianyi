# Pokémon DDPM 64

The released checkpoint produces 32 × 32 images. Its UNet and scheduler files match the Pokémon DDPM 32 release byte for byte. [Model](https://huggingface.co/schdoel/sd-class-Pokemon-64)

```sh
GPU_ID=0 bash tianyi/models/pokemon_ddpm_64/run.sh --seed 42 --output-dir /outputs/pokemon_ddpm_64
```

The archive used the complete Pokémon DDPM 32 run after independently verifying the first 20 outputs against this checkpoint. FID was **191.524630** and KID was **0.07250556**. [Evaluation](../../../evaluation/pokemon_genix/README.md)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model pokemon_ddpm_64
```
