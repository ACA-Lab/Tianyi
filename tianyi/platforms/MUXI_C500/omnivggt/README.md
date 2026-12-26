# OmniVGGT on MetaX C500

OmniVGGT estimates scene geometry from multiple views. This entry point takes RGB images and writes one depth map per view. It uses the same public checkpoint, 518-pixel input width, and RGB-only preprocessing as A100. [Checkpoint](https://huggingface.co/Livioni/OmniVGGT/tree/29c676258c17b950afc3f19daa62d726bc331116) · [Author implementation](https://github.com/Livioni/OmniVGGT-official/tree/c8cbfc6bcd57a07bf08a1f97804da9827847af8c)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example inputs · [kitchen-00.jpg](../../../models/omnivggt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/omnivggt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/omnivggt/run.sh \
  --images /workspace/tianyi/models/omnivggt/kitchen-00.jpg \
           /workspace/tianyi/models/omnivggt/kitchen-08.jpg \
  --output /outputs/depth.npz
```

The evaluation processes three views from each of five ETH3D scenes together. It measures mean AbsRel with one fitted scale per scene. The archived values were 0.024122 on C500 and 0.024097 on A100. [Dataset and scoring](../../../../evaluation/eth3d_scene_depth/README.md)

```sh
python3 -m evaluation.eth3d_scene_depth.evaluate_MUXIC500 --model omnivggt
```
