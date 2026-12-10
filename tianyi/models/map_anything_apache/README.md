# MapAnything Apache

Estimate depth maps, camera poses and intrinsics from multiple RGB views of a scene. The author pipeline uses BF16 autocast, a minibatch size of one and edge masking. The NPZ contains one depth map, pose and intrinsic matrix per view. [Checkpoint](https://huggingface.co/facebook/map-anything-apache/tree/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a) · [Author implementation](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/map_anything_apache/run.sh --images /workspace/tianyi/models/map_anything_apache/kitchen-00.jpg /workspace/tianyi/models/map_anything_apache/kitchen-08.jpg --output /outputs/scene.npz
python3 evaluation/eth3d_scene_depth/evaluate.py --model map_anything_apache
```

The original A100 run evaluated three views for each of five ETH3D scenes. Mean per-image AbsRel after scene-scale alignment was **0.06035435143858194**. [ETH3D protocol](../../../evaluation/eth3d_scene_depth/README.md)
