# Pokémon Gen IX distribution evaluation

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model pokemon_ddpm_32
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.pokemon_genix.evaluate_MUXIC500
```

The reference set uses the Pokémon HOME normal and shiny sprites for National Pokédex IDs 906–1025. It composites transparency over white and downsamples to 32 × 32 with nearest-neighbor interpolation. The evaluator downloads the source images from the pinned PokeAPI revision. The sprite copyright remains with its holders. [PokeAPI sprite sources and license](https://github.com/PokeAPI/sprites/tree/1b3b7c0a538dd2226ae08d0d2f8955125075bbd4)

The 100 generated images use seeds 42–141. PyTorch FID extracts the Inception pool3 features on CPU. FID uses diagonal covariance regularization of 1e-6. KID uses 100 subsets of 50 images from each set with NumPy seed 42. These exploratory scores describe the selected image distributions.
