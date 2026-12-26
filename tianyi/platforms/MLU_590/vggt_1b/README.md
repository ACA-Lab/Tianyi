# VGGT-1B on MLU590

VGGT-1B estimates camera intrinsics and world-to-camera poses from ordered RGB
views. It uses Meta's FP32 checkpoint, BF16 autocast for the backbone and FP32
prediction heads. [Checkpoint](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) · [Author source](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/vggt_1b/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/vggt_1b/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/vggt_1b/run.sh \
  --images /workspace/tianyi/models/vggt_1b/kitchen-00.jpg \
           /workspace/tianyi/models/vggt_1b/kitchen-08.jpg \
  --output /outputs/cameras.npz
```

The NPZ stores one extrinsic and one intrinsic matrix per input view, in input
order.

## Evaluation

```sh
python3 evaluation/co3d_pose/evaluate_MLU590.py --model vggt_1b
```

The evaluator downloads the same 50 CO3D scenes used on A100 and reports
mean relative pose AUC@30° across eight views per scene.
[Evaluation](../../../../evaluation/co3d_pose/README.md)
