# Hunyuan3D-2mv on MLU590

Tencent's shape model reconstructs a surface from three labeled views. It
uses FP16, 30 flow-matching steps, seed 42 and octree resolution 380.
[Checkpoint](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/3a761b539b29fe4ff64714813aa9560fd66f5de0)

## Inference

Example inputs · [mug-back.png](../../../models/hunyuan3d_2mv/mug-back.png) · [mug-left.png](../../../models/hunyuan3d_2mv/mug-left.png) · [mug.png](../../../models/hunyuan3d_2mv/mug.png)

```sh
bash tianyi/platforms/MLU_590/hunyuan3d_2mv/run.sh \
  --front /workspace/tianyi/models/hunyuan3d_2mv/mug.png \
  --left /workspace/tianyi/models/hunyuan3d_2mv/mug-left.png \
  --back /workspace/tianyi/models/hunyuan3d_2mv/mug-back.png --output /outputs/mesh.glb
```

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model hunyuan3d_2mv
```

The evaluator uses the first watertight object in HY3D-Bench test chunk 1263
and reports symmetric Chamfer distance after bounding-box normalization and
rigid ICP alignment.
[Evaluation protocol](../../../../evaluation/hy3d_test_object/README.md)
