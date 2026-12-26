# Hunyuan3D-2.1 on MLU590

Hunyuan3D-2.1 reconstructs an untextured mesh from one foreground image.
The shape pipeline downloads [Tencent's FP16 weights](https://huggingface.co/tencent/Hunyuan3D-2.1)
using the [A100 configuration](../../../models/hunyuan3d_21_shape/config.json).
It runs 50 flow-matching steps with guidance 5, seed 42 and octree resolution 384.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590).

Example input · [mug.png](../../../models/hunyuan3d_21_shape/mug.png)

```sh
bash tianyi/platforms/MLU_590/hunyuan3d_21_shape/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_21_shape/mug.png \
  --output /outputs/shape.glb
```

## Evaluation

```sh
python3 evaluation/gso_tableware/evaluate_MLU590.py --model hunyuan3d_21_shape
```

The [GSO test](../../../../evaluation/gso_tableware/README.md) uses one view of
one tableware set. It samples 20,000 points per mesh and measures symmetric
Chamfer distance after alignment. The mesh and `metrics.json` are saved
under `outputs/hunyuan3d_21_shape/gso_tableware-mlu590/`.
