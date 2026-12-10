# Depth Anything 3 Base

Predict single-view relative depth with the DA3 Base checkpoint. The A100 run used the author's upper-bound resize at resolution 392 and default inference autocast. The command saves a two-dimensional floating-point depth array. [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) · [Checkpoint](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/da3_base/run.sh --image /workspace/tianyi/models/da3_base/castle.jpg --output /outputs/depth.npy
python3 evaluation/nyuv2_relative_depth/evaluate.py --model da3_base
```

On 100 NYUv2 test frames, the median-aligned mean AbsRel was **0.0870758744**, RMSE was **0.3602220151 m**, and δ₁ was **0.9152690309**. [Evaluation protocol](../../../evaluation/nyuv2_relative_depth/README.md)
