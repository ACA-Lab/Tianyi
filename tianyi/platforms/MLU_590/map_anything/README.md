# MapAnything on MLU590

MapAnything estimates depth, camera poses and intrinsics from several RGB views of the same scene. The MLU entry point downloads the same Hugging Face checkpoint as A100 and uses BF16 autocast, one view per inference minibatch and edge masking. It saves depth and camera arrays in an NPZ file.

## Inference

Example inputs · [kitchen-00.jpg](../../../models/map_anything/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/map_anything/kitchen-08.jpg)

```bash
bash tianyi/platforms/MLU_590/map_anything/run.sh \
  --images /workspace/tianyi/models/map_anything/kitchen-00.jpg \
           /workspace/tianyi/models/map_anything/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```bash
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model map_anything
```

The evaluator downloads the ETH3D RGB and depth files, then scores three views from each of five scenes. It uses one median scale per scene before reporting mean AbsRel.
