# TripoSR-iOS on MLU590

This entry reconstructs a mesh from a single image. The published ONNX
encoder and decoder run in FP32 on MLU590. The input is resized to 512 × 512
and scaled to [0, 1]. The extractor uses a 64³ density grid and its 75th percentile.
[Model card](https://huggingface.co/jc-builds/triposr-ios/blob/f0c7507db372e147d97f7d3e502d67b022a0c751/README.md)

## Inference

Example input · [mug.png](../../../models/triposr_ios/mug.png)

```sh
bash tianyi/platforms/MLU_590/triposr_ios/run.sh \
  --image /workspace/tianyi/models/triposr_ios/mug.png --output /outputs/mesh.ply
```

## Evaluation

```sh
python3 evaluation/gso_triposr_ios/evaluate_MLU590.py --model triposr_ios
```

The evaluator compares the predicted and reference GSO tableware meshes
using 20,000 surface samples per mesh and rigid ICP.
[Evaluation protocol](../../../../evaluation/gso_triposr_ios/README.md)
