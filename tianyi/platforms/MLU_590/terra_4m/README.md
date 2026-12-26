# Terra-4M on MLU590

Terra-4M generates 256 × 256 grayscale terrain heightmaps. The launcher restores the published Flax checkpoint, maps convolution weights to PyTorch, and runs the 200-step sampler on MLU590. JAX on CPU supplies the seeded initial noise. [Checkpoint](https://huggingface.co/novaia/terra-4m/tree/c432ea63b7274e117c86a7ead8aa6a9e167840af)

## Inference

```sh
tianyi/platforms/MLU_590/terra_4m/run.sh --seed 42 --output-dir /outputs/terrain
```

## Evaluation

```sh
python3 evaluation/usgs_terrain/evaluate_MLU590.py --model terra_4m
```

The exploratory 100-image evaluation uses five fixed USGS 3DEP source tiles. Clean-FID KID was 0.221812 on A100 and 0.220833 on MLU590.
