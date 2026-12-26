# InstantMesh on MLU590

[InstantMesh](https://huggingface.co/TencentARC/InstantMesh) generates six views of an object with [Zero123++](https://huggingface.co/sudo-ai/zero123plus-v1.2) and reconstructs a mesh with vertex colors. It uses FP16 for view synthesis and FP32 for mesh reconstruction. The first run fetches the [pinned checkpoints and DINO configuration](../../../models/instantmesh/config.json) from Hugging Face.

## Inference

The input background is kept. The default sampler uses 8 Euler ancestral steps and guidance 4.

Example input · [mug.png](../../../models/instantmesh/mug.png)

```bash
bash tianyi/platforms/MLU_590/instantmesh/run.sh \
  --image /workspace/tianyi/models/instantmesh/mug.png --seed 42 \
  --output /outputs/mesh.obj
```

## Evaluation

```bash
python3 evaluation/gso_instantmesh/evaluate_MLU590.py --model instantmesh
```

The [GSO evaluation](../../../../evaluation/gso_instantmesh/README.md) uses the same ten input views, per-object seeds and reference meshes as A100. It samples 10,000 points per mesh and aligns each pair with similarity ICP. Mean squared Chamfer distance was 0.00561440 on MLU590 and 0.00574114 on A100.
