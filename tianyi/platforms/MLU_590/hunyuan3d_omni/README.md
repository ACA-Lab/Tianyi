# Hunyuan3D-Omni on MLU590

[Hunyuan3D-Omni](https://huggingface.co/tencent/Hunyuan3D-Omni) reconstructs
a mesh from an RGBA image and the dimensions of its bounding box. Divide
the three side lengths by the longest side before passing them to `--bbox`.

## Inference

The first run downloads the Hunyuan3D
checkpoint and [DINOv2-Large](https://huggingface.co/facebook/dinov2-large)
from Hugging Face. The A100 and MLU590 entries share the same sampling
configuration with 12 Euler steps, guidance 4.5 and octree resolution 256.

Example input · [input.png](../../../models/hunyuan3d_omni/input.png)

```bash
bash tianyi/platforms/MLU_590/hunyuan3d_omni/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_omni/input.png \
  --bbox 0.95 0.95 1.0 --seed 42 --output /outputs/shape.glb
```

## Evaluation

```bash
python3 evaluation/hy3d_omni_bbox/evaluate_MLU590.py --model hunyuan3d_omni
```

The [HY3D-Bench evaluation](../../../../evaluation/hy3d_omni_bbox/README.md)
downloads view 000 and the reference mesh for one object. It derives the box
from that reference and reports Chamfer-L1 after rigid alignment.
