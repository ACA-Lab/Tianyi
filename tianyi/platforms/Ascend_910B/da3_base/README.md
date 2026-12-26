# Depth Anything 3 Base on Ascend 910B

The runner downloads [depth-anything/DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE) and saves a relative depth map as a NumPy array.

```bash
bash tianyi/platforms/Ascend_910B/da3_base/run.sh --image /workspace/tianyi/models/da3_base/castle.jpg --output /outputs/da3_base/depth.npy
```

Evaluate median-aligned relative depth on the Eigen crop on 100 [NYUv2 frames](../../../../evaluation/nyuv2_relative_depth/).

```bash
python3 evaluation/nyuv2_relative_depth/evaluate_ascend910b.py --model da3_base
```
