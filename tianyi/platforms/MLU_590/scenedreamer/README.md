# SceneDreamer on MLU590

[SceneDreamer](https://github.com/FrozenBurning/SceneDreamer) builds a 3D landscape from a seed and renders a camera view. The first run downloads the [released generator](https://huggingface.co/FrozenBurning/SceneDreamer/tree/a5c51c788161ae1cce5befe3ee063e20d082a055). The MLU renderer uses Triton for voxel traversal and hash-grid interpolation.

## Inference

```sh
bash tianyi/platforms/MLU_590/scenedreamer/run.sh --seed 42 --output-dir /outputs/scenedreamer/seed42
```

Camera mode 4 renders a 960 × 540 frame with 40 samples per ray. The image is saved as `camera_04/rgb_render/00000.png` in the output directory.

## Evaluation

Prepare the [shared terrain maps and style vectors](../../../../evaluation/scenedreamer_kid/README.md).

```sh
python3 evaluation/scenedreamer_kid/evaluate_MLU590.py --model scenedreamer \
  --terrain-dir outputs/scenedreamer/terrain --latent-dir outputs/scenedreamer/terrain
```

Each seed from 42 to 46 generates one landscape. The scorer compares the five original PNGs with [five Wikimedia Commons photographs](../../../../evaluation/scenedreamer_kid/references.json) using Inception-v3 features on MLU590. This small KID sample is specific to the benchmark.
