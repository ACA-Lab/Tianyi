# VGGT-1B

Estimate camera intrinsics and world-to-camera extrinsics from ordered RGB views. The A100 run loaded Meta’s VGGT-1B in FP32 and used BF16 autocast for the forward pass. The output NPZ contains one 3 × 4 extrinsic and one 3 × 3 intrinsic matrix per image, with the leading batch dimension preserved. [Model weights](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) · [VGGT source and licence](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/vggt_1b/run.sh --images /workspace/tianyi/models/vggt_1b/kitchen-00.jpg /workspace/tianyi/models/vggt_1b/kitchen-08.jpg --output /outputs/cameras.npz
python3 evaluation/co3d_pose/evaluate.py --model vggt_1b
```

On one A100, VGGT scored **0.9722380952380952** mean relative pose AUC@30° on 50 CO3D scenes with eight views each. This measurement uses the Visual Geometry Grounded Transformer by Wang et al. [CO3D evaluation](../../../evaluation/co3d_pose) · [VGGT paper](https://arxiv.org/abs/2503.11651)
