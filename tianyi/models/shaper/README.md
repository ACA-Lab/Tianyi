# ShapeR

[ShapeR](https://github.com/facebookresearch/ShapeR) reconstructs a mesh from a point cloud, multiview images, camera parameters and a caption. The launcher runs the author pipeline on one A100 using the shared CUDA 12.4 image with pinned weights from Hugging Face and the archived CLIP text encoder from ModelScope.

## Inference

The default balance preset uses 16 views and 25 flow steps. The sampler draws FP32 noise with seed 613.

```bash
tianyi/models/shaper/run.sh --input outputs/object.pkl --output-dir outputs/shaper
```

Use a trusted preprocessed ShapeR pickle as input.

## Evaluation

Run the [geometry benchmark](../../../evaluation/shaper_geometry/) on the public lemon scene. The command downloads the sample, reconstructs the mesh and writes `metrics.json` beside it.

```bash
scripts/run_a100.sh a100-cu124-shaper python -m evaluation.shaper_geometry.evaluate --output-dir outputs/shaper
```
