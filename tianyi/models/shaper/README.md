# ShapeR

[ShapeR](https://github.com/facebookresearch/ShapeR) reconstructs a mesh from a point cloud, multiview images, camera parameters and a caption. The launcher runs the author pipeline on one A100 using the shared CUDA 12.4 image with pinned weights from Hugging Face and the archived CLIP text encoder from ModelScope.

```bash
tianyi/models/shaper/run.sh --input outputs/object.pkl --output-dir outputs/shaper
```

Use a trusted preprocessed ShapeR pickle as input. See the [geometry evaluation](../../../evaluation/shaper_geometry/) for the public example and benchmark.
