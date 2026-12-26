# RenderFormer HDR evaluation

The evaluation downloads 100 fixed [Google Scanned Objects meshes](https://research.google/resources/datasets/scanned-objects-by-google-research/) from Gazebo Fuel and places each mesh in a Cornell-box scene. Blender 4.0.2 renders the reference images with Cycles CUDA at 256 × 256, 4,096 samples per pixel, adaptive sampling and OpenImageDenoise. Both platforms use the same HDF5 scenes, FP16 inference and CPU scorer. The primary metric is mean log-HDR MAE. The scorer also records linear HDR MAE, tone-mapped PSNR and tone-mapped SSIM. [Scene settings](scenes.json)

Run preparation, reference rendering, inference and scoring on A100 with the A100 image.

```bash
python3 -m evaluation.renderformer_hdr.evaluate --output-dir outputs/renderformer-a100
```

For C500 evaluation, first prepare the scenes and render the references on a CUDA host with the A100 image.

```bash
python3 -m evaluation.renderformer_hdr.evaluate --references-only --output-dir outputs/renderformer-reference
```

Make the resulting `prepared/` and `reference/` directories available on the C500 host. With the shared C500 image and `MUXI_RENDER_DEVICE` set, run inference and scoring against those files.

```bash
python3 -m evaluation.renderformer_hdr.evaluate_MUXIC500 \
  --reference-root /path/to/renderformer-reference --output-dir outputs/renderformer-c500
```

The evaluator writes the aggregate and per-scene metrics under `metrics/`.
