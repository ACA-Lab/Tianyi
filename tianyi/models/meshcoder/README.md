# MeshCoder

Turn a point cloud into an editable Blender model using one A100. Inference takes an NPZ with `points` of shape `(1, 16384, 3)`. The published checkpoint requires accepting its Hugging Face terms and passing `HF_TOKEN`. [Author source](https://github.com/InternRobotics/MeshCoder/tree/2f7b3e45ee515caf6bb152a2fad06a1298612496) · [Checkpoint](https://huggingface.co/InternRobotics/MeshCoder/tree/f1490abdbce75db6886b88bcfce9fbec250b5596)

Example input · [cube-samples.npz](cube-samples.npz)

```bash
bash scripts/run_a100.sh a100-cu124-meshcoder python -m tianyi.models.meshcoder.infer \
    --points /workspace/tianyi/models/meshcoder/cube-samples.npz --output /outputs/table/generated.py

bash tianyi/models/meshcoder/render.sh outputs/table/generated.py outputs/table/prediction.ply
```

The renderer runs the generated instructions in an isolated Blender 4.0.2 container. Both steps use the same A100 image. [Blender source](https://download.blender.org/source/blender-4.0.2.tar.xz) · [Table evaluation](../../../evaluation/meshcoder_table/README.md)
