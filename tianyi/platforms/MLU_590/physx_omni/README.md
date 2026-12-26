# PhysX-Omni on MLU590

[PhysX-Omni](https://huggingface.co/ACERobotics/PhysX-Omni) reconstructs a mesh from one object photo.
The vision-language model describes the object and predicts a 64³ voxel grid for each part. TRELLIS decodes the parts into individual meshes and saves their union.

## Inference

The loader derives
the foreground mask from the background. It downloads the model, Qwen processor,
TRELLIS weights and DINOv2 encoder on first use. The description and part files
are written next to the mesh.

Example input · [mug.png](../../../models/physx_omni/mug.png)

```sh
bash tianyi/platforms/MLU_590/physx_omni/run.sh \
  --image /workspace/tianyi/models/physx_omni/mug.png \
  --output /outputs/physx_omni/mesh.ply
```

## Evaluation

The [GSO test](../../../../evaluation/physx_gso/README.md) uses one view of the
FIRE_ENGINE object. It samples 20,000 points on the mesh and reports symmetric
Chamfer-L1 after rigid alignment. Lower values indicate a closer surface match.

```sh
python3 evaluation/physx_gso/evaluate_MLU590.py --model physx_omni
```
