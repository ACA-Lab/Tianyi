# MapAnything v1 on MLU590

The v1 checkpoint reconstructs depth and camera geometry from images of the same scene. It uses the author pipeline with BF16 autocast, one view per minibatch and edge masking. The first run downloads the pinned Hugging Face checkpoint. The output NPZ contains depth maps, poses and intrinsics.

## Inference

Example inputs · [kitchen-00.jpg](../../../models/map_anything_v1/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/map_anything_v1/kitchen-08.jpg)

```bash
bash tianyi/platforms/MLU_590/map_anything_v1/run.sh \
  --images /workspace/tianyi/models/map_anything_v1/kitchen-00.jpg \
           /workspace/tianyi/models/map_anything_v1/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```bash
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model map_anything_v1
```

The ETH3D evaluation uses three views per scene across five scenes. It reports mean AbsRel after aligning one median scale per scene.
