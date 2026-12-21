# Hunyuan3D-Omni bounding-box evaluation

The evaluator uses view zero and the watertight mesh for one HY3D-Bench test object. It divides the ground-truth mesh extents by their largest dimension and passes them to the model alongside the image. The score uses 20,000 surface samples per mesh, independent bounding-box normalization, and up to 20 rigid ICP iterations before symmetric Chamfer-L1. [Frozen fixture](../hy3d_test_object/fixture.json)

For C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated
render node. Both platforms use the same box condition and 12 Euler steps.
Chamfer-L1 was 0.024205 on C500 and 0.024026 on A100 with the same scorer.

```sh
python3 -m evaluation.hy3d_omni_bbox.evaluate_MUXIC500 --model hunyuan3d_omni
```

The C500 run saves `generated.glb` and `metrics.json` in `outputs/hunyuan3d_omni/hy3d_omni_bbox_muxic500/`.
