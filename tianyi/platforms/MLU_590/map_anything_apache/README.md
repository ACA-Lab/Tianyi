# MapAnything Apache on MLU590

The Apache-licensed checkpoint estimates depth and camera parameters from several RGB views. It uses the same image loading, BF16 autocast and edge masking as the A100 entry point. The first run downloads the pinned Hugging Face checkpoint. The output NPZ contains depth maps, poses and intrinsics.

## Inference

Example inputs · [kitchen-00.jpg](../../../models/map_anything_apache/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/map_anything_apache/kitchen-08.jpg)

```bash
bash tianyi/platforms/MLU_590/map_anything_apache/run.sh \
  --images /workspace/tianyi/models/map_anything_apache/kitchen-00.jpg \
           /workspace/tianyi/models/map_anything_apache/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```bash
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model map_anything_apache
```

The ETH3D evaluation uses three views per scene across five scenes. It reports mean AbsRel after aligning one median scale per scene.
