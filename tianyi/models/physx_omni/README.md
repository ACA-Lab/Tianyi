# PhysX-Omni

Generate part meshes and a combined mesh from a single image. The A100 entry point uses the author's voxel parser and an eight-step TRELLIS geometry decoder. [Model card](https://huggingface.co/ACERobotics/PhysX-Omni) · [GSO evaluation](../../../evaluation/physx_gso/)

Example input · [mug.png](mug.png)

```sh
bash scripts/run_a100.sh a100-cu124-physx-omni python -m tianyi.models.physx_omni.infer --image /workspace/tianyi/models/physx_omni/mug.png --output /outputs/physx-omni/combined.ply
```
