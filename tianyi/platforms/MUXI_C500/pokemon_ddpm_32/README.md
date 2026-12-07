# Pokémon DDPM 32 on MetaX C500

The [published DDPM](https://huggingface.co/schdoel/sd-class-Pokemon-32) generates 32 × 32 sprites from Gaussian noise. Both platforms use FP32 weights, 1,000 denoising steps, and batches of four for evaluation.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/pokemon_ddpm_32/run.sh --seed 42 --count 4 --output-dir /outputs/pokemon_ddpm_32
```

The [Pokémon Gen IX evaluation](../../../../evaluation/pokemon_genix/README.md) compares 100 outputs from seeds 42–141 with 240 normal and shiny Pokémon HOME sprites. The archived FID was 191.7092 on C500 and 191.5246 on A100.

```sh
python3 -m evaluation.pokemon_genix.evaluate_MUXIC500
```
