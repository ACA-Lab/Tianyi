# Depth Anything 3 Nested Giant-Large 1.1 on Ascend 910B

The runner downloads [depth-anything/DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1) and saves a metric depth map as a NumPy array.

```bash
bash tianyi/platforms/Ascend_910B/da3_nested_giant_large/run.sh --image /workspace/tianyi/models/da3_nested_giant_large/castle.jpg --output /outputs/da3_nested_giant_large/depth.npy
```

Evaluate metric depth in metres without scale alignment on 100 [NYUv2 frames](../../../../evaluation/nyuv2_metric_depth/).

```bash
python3 evaluation/nyuv2_metric_depth/evaluate_ascend910b.py --model da3_nested_giant_large
```
