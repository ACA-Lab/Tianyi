# InstantMesh

Generate six views from one image and reconstruct a vertex-colored OBJ on one A100. The launcher downloads the InstantMesh and Zero123++ checkpoints from Hugging Face. The input should already isolate the subject. [Model card](https://huggingface.co/TencentARC/InstantMesh) · [GSO evaluation](../../../evaluation/gso_instantmesh/)

```sh
bash scripts/run_a100.sh a100-cu124-instantmesh python -m tianyi.models.instantmesh.infer --image /workspace/docs/examples/mug.png --output /outputs/mesh.obj
```
