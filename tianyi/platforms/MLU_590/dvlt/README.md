# Déjà View Looping Transformer on MLU590

DVLT estimates depth, 3D points, intrinsics and camera poses from RGB views.
It uses the author's DINOv2 backbone and BF16 inference with FP32 geometry
heads. [Checkpoint](https://huggingface.co/nvidia/dvlt/tree/20f919875a00ee3ab2e840f2f31580f4652b7c5e) · [Author source](https://github.com/nv-tlabs/dvlt/tree/f59bb18259ab446a7585c4f47731a77cfdefa426)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/dvlt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/dvlt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/dvlt/run.sh \
  --images /workspace/tianyi/models/dvlt/kitchen-00.jpg \
           /workspace/tianyi/models/dvlt/kitchen-08.jpg \
  --output /outputs/scene.npz
```

The NPZ contains one depth map, point map, intrinsics matrix and camera-to-world
transform per view. The input order is preserved.

## Evaluation

```sh
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model dvlt
```

The evaluator uses the same 15 ETH3D views as A100 and applies the model's
504-pixel resize and multiple-of-14 crop to the reference depths before scoring.
[ETH3D evaluation](../../../../evaluation/eth3d_scene_depth/README.md)
