# MapAnything on MetaX C500

MapAnything estimates depth maps, camera poses, and intrinsics from multiple RGB views of a scene. The C500 runner uses the same checkpoint and author pipeline as A100, including BF16 autocast, a minibatch size of one, and edge masking. [Checkpoint](https://huggingface.co/facebook/map-anything/tree/a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa) · [Author implementation](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. It saves the depth and camera arrays in `scene.npz`. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example inputs · [kitchen-00.jpg](../../../models/map_anything/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/map_anything/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/map_anything/run.sh \
  --images /workspace/tianyi/models/map_anything/kitchen-00.jpg \
           /workspace/tianyi/models/map_anything/kitchen-08.jpg \
  --output /outputs/scene.npz
```

The evaluation jointly processes three views for each of five ETH3D scenes. It reports mean AbsRel after fitting one depth scale per scene. Archived AbsRel was 0.020402 on C500 and 0.020418 on A100. A C500 replay using the shared image scored 0.020394. [Dataset and scoring](../../../../evaluation/eth3d_scene_depth/README.md)

```sh
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model map_anything
```
