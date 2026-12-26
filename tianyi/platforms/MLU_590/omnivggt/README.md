# OmniVGGT on MLU590

[OmniVGGT](https://huggingface.co/Livioni/OmniVGGT/tree/29c676258c17b950afc3f19daa62d726bc331116) estimates depth from several RGB views of the same scene. The model takes no camera poses, intrinsics or depth measurements in this setup.

## Inference

The archive `outputs/depths.npz` contains one depth map per view, named `depth_0` and `depth_1` in input order.

Example inputs · [kitchen-00.jpg](../../../models/omnivggt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/omnivggt/kitchen-08.jpg)

```bash
tianyi/platforms/MLU_590/omnivggt/run.sh \
  --images /workspace/tianyi/models/omnivggt/kitchen-00.jpg \
           /workspace/tianyi/models/omnivggt/kitchen-08.jpg \
  --output /outputs/depths.npz
```

## Evaluation

The [ETH3D evaluation](../../../../evaluation/eth3d_scene_depth/README.md) runs three views together for each of five scenes. It fits a single depth scale per scene and averages the absolute relative error (AbsRel) across all 15 views.

```bash
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model omnivggt
```

Mean AbsRel was 0.024122 on MLU590 and 0.024097 on A100. Lower is better.
