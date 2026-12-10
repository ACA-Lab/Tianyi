# MapAnything

Estimate depth maps, camera poses and intrinsics from multiple RGB views of a scene. The author pipeline uses BF16 autocast, a minibatch size of one and edge masking. The NPZ contains one depth map, pose and intrinsic matrix per view. [Checkpoint](https://huggingface.co/facebook/map-anything/tree/a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa) · [Author implementation](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/map_anything/run.sh --images /workspace/tianyi/models/map_anything/kitchen-00.jpg /workspace/tianyi/models/map_anything/kitchen-08.jpg --output /outputs/scene.npz
python3 evaluation/eth3d_scene_depth/evaluate.py --model map_anything
```

The original A100 run evaluated three views for each of five ETH3D scenes. Mean per-image AbsRel after scene-scale alignment was **0.020417583857973418**. [ETH3D protocol](../../../evaluation/eth3d_scene_depth/README.md)
