# Terra-4M on MetaX C500

Terra-4M generates 256 × 256 grayscale terrain heightmaps from noise.
It uses the [published Flax checkpoint](https://huggingface.co/novaia/terra-4m/tree/c432ea63b7274e117c86a7ead8aa6a9e167840af)
at step 3,982,014. JAX generates the initial noise on CPU and computes the
[A100 diffusion schedule](../../../models/terra_4m/architecture.py).
The PyTorch denoiser runs on C500 with BF16 residual blocks, FP32
accumulation and an FP32 output projection.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card. Run from the repository root to download the
checkpoint from Hugging Face and generate one heightmap in 200 steps.

```sh
bash tianyi/platforms/MUXI_C500/terra_4m/run.sh --seed 42 --output-dir /outputs/terrain
```

## Evaluation

The [USGS 3DEP evaluation](../../../../evaluation/usgs_terrain/README.md)
compares 100 generated images with 100 elevation windows from five public
USGS tiles. The shared Clean-FID scorer extracts features on CPU in batches
of 16. It reports KID and FID in `outputs/terra_4m/usgs_muxic500/metrics.json`.

```sh
python3 -m evaluation.usgs_terrain.evaluate_MUXIC500
```
