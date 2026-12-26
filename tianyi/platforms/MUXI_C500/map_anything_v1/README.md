# MapAnything v1 on MetaX C500

MapAnything v1 uses Meta's first public MapAnything checkpoint to estimate depth, poses, and intrinsics jointly from multiple views. The C500 runner uses the same checkpoint, BF16 autocast, edge masking, and minibatch size of one as the A100 reference. [Checkpoint](https://huggingface.co/facebook/map-anything-v1/tree/515f332b34d0751c262da4a625327b6110db8f66)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Put the input images under `outputs/` and run the command from the repository root to save the scene arrays. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/map_anything_v1/run.sh \
  --images /outputs/first.png /outputs/second.png --output /outputs/scene.npz
```

The ETH3D probe evaluates three jointly inferred views from each of five scenes. It uses the same depth scale for all three views in a scene. The archived mean AbsRel was 0.060611 on C500 and 0.060771 on A100. [Dataset and scoring](../../../../evaluation/eth3d_scene_depth/README.md)

```sh
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model map_anything_v1
```
