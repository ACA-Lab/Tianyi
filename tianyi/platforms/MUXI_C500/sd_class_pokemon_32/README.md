# SD Class Pokémon 32 on MetaX C500

The [JKSoon DDPM](https://huggingface.co/JKSoon/sd-class-pokemon) generates 32 × 32 images from Gaussian noise. Both platforms use the published FP32 checkpoint, 1,000 denoising steps and batches of four for evaluation.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sd_class_pokemon_32/run.sh --seed 42 --count 4 --output-dir /outputs/sd_class_pokemon_32
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses 100 generated images from seeds 42–141 and 151 first-generation PokeAPI artwork references. The archived FID was 253.7147 on C500 and 253.4977 on A100.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model sd_class_pokemon_32
```
