# MapAnything Apache on MetaX C500

MapAnything Apache estimates depth maps, camera poses, and intrinsics from multiple RGB views. It uses the authors' Apache-licensed checkpoint. Both C500 and A100 use BF16 autocast, a minibatch size of one, and edge masking. [Checkpoint](https://huggingface.co/facebook/map-anything-apache/tree/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Put the input views under `outputs/` and run this command from the repository root to save the depth and camera arrays. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/map_anything_apache/run.sh \
  --images /outputs/first.png /outputs/second.png --output /outputs/scene.npz
```

The ETH3D evaluation jointly processes three views from each of five scenes, then fits one scale per scene before calculating AbsRel. The archived AbsRel was 0.060846 on C500 and 0.060354 on A100. [Dataset and scoring](../../../../evaluation/eth3d_scene_depth/README.md)

```sh
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model map_anything_apache
```
