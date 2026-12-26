# Hunyuan3D-2mini Turbo on MLU590

Tencent's shape model reconstructs a surface from one RGBA image. It
uses FP16, 5 flow-matching steps, seed 42 and octree resolution 380.
[Checkpoint](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6)

## Inference

Example input · [mug.png](../../../models/hunyuan3d_2mini_turbo/mug.png)

```sh
bash tianyi/platforms/MLU_590/hunyuan3d_2mini_turbo/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_2mini_turbo/mug.png \
  --output /outputs/mesh.glb
```

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model hunyuan3d_2mini_turbo
```

The evaluator uses the first watertight object in HY3D-Bench test chunk 1263
and reports symmetric Chamfer distance after bounding-box normalization and
rigid ICP alignment.
[Evaluation protocol](../../../../evaluation/hy3d_test_object/README.md)
