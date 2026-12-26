# SD Class Pokémon 64 on MetaX C500

This [unconditional DDPM](https://huggingface.co/hangjoni/sd-class-pokemon-64) generates 64 × 64 images from Gaussian noise. Both launchers use the published FP32 weights and 1,000 denoising steps with one CUDA generator per image.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sd_class_pokemon_64/run.sh --seed 42 --output-dir /outputs/sd_class_pokemon_64
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images with 151 first-generation PokeAPI artwork references. The archived FID was 196.2658 on C500 and 196.0770 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model sd_class_pokemon_64
```
