# TRELLIS Normal on MLU590

[TRELLIS Normal v0.1](https://huggingface.co/Stable-X/trellis-normal-v0-1)
reconstructs a mesh from a camera-space normal map. Use an RGBA PNG with a
foreground mask in the alpha channel. Both sampling stages use 12 steps.
The MLU pipeline uses FlashAttention for dense and sparse layers.

## Inference

The first run downloads the Stable-X
checkpoint and Meta's DINOv2 encoder weights.

Example input · [mug-normals.png](../../../models/trellis_normal/mug-normals.png)

```sh
bash tianyi/platforms/MLU_590/trellis_normal/run.sh \
  --image /workspace/tianyi/models/trellis_normal/mug-normals.png --seed 42 \
  --output /outputs/mesh.ply
```

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model trellis_normal
```

The [HY3D-Bench evaluator](../../../../evaluation/hy3d_test_object/README.md)
downloads view 000 and the reference mesh for one test object. It reconstructs
the mesh with seed 42 and reports Chamfer-L1 after rigid alignment.
