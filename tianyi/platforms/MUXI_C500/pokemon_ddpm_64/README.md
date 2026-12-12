# Pokémon DDPM 64 on MetaX C500

The [published checkpoint](https://huggingface.co/schdoel/sd-class-Pokemon-64/tree/02bd2ef9eecbea771a0710415b61fb3fd217e3e5)
generates 32 × 32 sprites from Gaussian noise. The release name includes
“64”, but its UNet and scheduler match the 32 × 32 model. Both platforms
use FP32, 1,000 DDPM steps and batches of four for evaluation.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE`. The runner downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/pokemon_ddpm_64/run.sh \
  --seed 42 --count 4 --output-dir /outputs/pokemon_ddpm_64
```

## Evaluation

The [Gen IX benchmark](../../../../evaluation/pokemon_genix/README.md)
compares 100 images from seeds 42–141 with 240 reference sprites. It
computes FID and polynomial KID on CPU.

```sh
python3 -m evaluation.pokemon_genix.evaluate_MUXIC500 --model pokemon_ddpm_64
```
