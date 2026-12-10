# PhysX-Anything

Generate a mesh from the model’s object description and part voxels. The A100 entry point uses the pinned Qwen processor and the controlled TRELLIS geometry decoder. It saves the generated descriptions alongside the mesh. [Model card](https://huggingface.co/Caoza/PhysX-Anything) · [GSO evaluation](../../../evaluation/physx_gso/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-physx-anything python -m tianyi.models.physx_anything.infer --image /workspace/tianyi/models/physx_anything/mug.png --output /outputs/physx-anything/mesh.ply
```
