# TripoSG on MLU590

TripoSG reconstructs a mesh from a single image with a foreground alpha mask.
It crops and pads the object on white, then uses FP16, 2,048 tokens, 50
sampling steps and hierarchical marching cubes at depths 7 and 8.
[Model](https://huggingface.co/VAST-AI/TripoSG/tree/2c1c516d22d58db486a058d98d31bb6177344e06)

## Inference

Example input · [mug.png](../../../models/triposg/mug.png)

```sh
bash tianyi/platforms/MLU_590/triposg/run.sh \
  --image /workspace/tianyi/models/triposg/mug.png --output /outputs/object.obj
```

## Evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate_MLU590.py --model triposg
```

The evaluator downloads the HY3D-Bench test fixture and measures symmetric
Chamfer-L1 after bounding-box normalization and rigid ICP alignment.
