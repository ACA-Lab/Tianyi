# PhysX-Anything on Ascend 910B

Reconstruct a single mesh from an object image. The first run downloads [PhysX-Anything](https://huggingface.co/Caoza/PhysX-Anything), the [Qwen processor](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large/tree/25e0d31ffbebe4b5a97464dd851910efc3002d96) and DINOv2.

```bash
bash tianyi/platforms/Ascend_910B/physx_anything/run.sh \
  --image /workspace/tianyi/models/physx_anything/mug.png --output /outputs/physx_anything/mesh.ply
```

Measure symmetric Chamfer-L1 on the [GSO fire engine](../../../../evaluation/physx_gso/) after ICP alignment.

```bash
python3 -m evaluation.physx_gso.evaluate_ascend910b --model physx_anything
```
