# UltraShape on MLU590

[UltraShape](https://github.com/PKU-YuanGroup/UltraShape-1.0/tree/5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66)
refines a coarse mesh using an RGBA view of the same object.
The MLU entry shares the [A100 settings](../../../models/ultrashape/README.md)
and downloads [UltraShape](https://huggingface.co/infinith/UltraShape)
and [DINOv2](https://huggingface.co/facebook/dinov2-large) from Hugging Face.

## Inference

The run uses 50 steps and 32,768
latents. Seed 42 controls diffusion. The author's surface sampler draws
points separately, so repeated runs can produce different meshes.

Example inputs · [cube.glb](../../../models/ultrashape/cube.glb) · [cube-view-0.png](../../../models/ultrashape/cube-view-0.png)

```sh
bash tianyi/platforms/MLU_590/ultrashape/run.sh \
  --image /workspace/tianyi/models/ultrashape/cube-view-0.png \
  --coarse /workspace/tianyi/models/ultrashape/cube.glb --output /outputs/refined.glb
```

## Evaluation

Run the [A100 evaluation](../../../../evaluation/hy3d_mesh_refinement/README.md)
once and copy `outputs/ultrashape/hy3d_mesh_refinement/coarse.glb` to the
same path on the MLU host. Use `--coarse` to point to a different location.

```sh
python3 evaluation/hy3d_mesh_refinement/evaluate_MLU590.py --model ultrashape
```

The evaluator downloads the matching view and reference mesh from
[HY3D-Bench](https://huggingface.co/datasets/tencent/HY3D-Bench). It reports
the symmetric Chamfer distance before and after refinement in
`outputs/ultrashape/hy3d-mesh-refinement-mlu590/metrics.json`.
