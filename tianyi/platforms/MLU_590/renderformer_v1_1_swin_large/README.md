# RenderFormer v1.1 Swin Large on MLU590

[RenderFormer](https://huggingface.co/microsoft/renderformer-v1.1-swin-large/tree/d45d4531548a809ab8e5eb474cc7d89be3f90b34) predicts a 256 × 256 HDR image from a triangle mesh, surface materials and a camera.

## Inference

Save the HDF5 scene as `outputs/scene.h5` with datasets `triangles`, `texture`, `vn`, `c2w` and `fov`. The command saves the floating-point image to `outputs/hdr.npy`.

```bash
tianyi/platforms/MLU_590/renderformer_v1_1_swin_large/run.sh \
    --input /outputs/scene.h5 --output /outputs/hdr.npy
```

## Evaluation

The evaluator builds 100 scenes from [Google Scanned Objects](https://research.google/resources/datasets/scanned-objects-by-google-research/) (Google LLC, CC BY 4.0) and renders references with Blender Cycles. To try the example above, copy the first scene from `outputs/renderformer_v1_1_swin_large/gso-hdr-mlu590/scenes/0000/scene.h5`.

```bash
python3 evaluation/gso_renderformer/evaluate_MLU590.py --model renderformer_v1_1_swin_large
```

Mean absolute error on `log10(1 + HDR)` was 0.036099 on MLU590 and 0.035899 on A100. Lower is better.
