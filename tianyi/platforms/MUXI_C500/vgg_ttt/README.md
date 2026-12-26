# VGG-T³ on MetaX C500

VGG-T³ estimates scene depth, camera poses and 3D points from multiple RGB views. Both platforms load the same full checkpoint and use BF16 autocast for one test-time update per scene. [Checkpoint](https://huggingface.co/nvidia/vgg-ttt/tree/2bd0869b45f919791e80cda723925be2f030fe02) · [Author source and license](https://github.com/nv-dvl/vgg-ttt/tree/5b2d02d0598da9544e1dfa3b13a24ba09257a07f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads the weights from Hugging Face.

Example inputs · [kitchen-00.jpg](../../../models/vgg_ttt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/vgg_ttt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/vgg_ttt/run.sh \
  --images /workspace/tianyi/models/vgg_ttt/kitchen-00.jpg \
           /workspace/tianyi/models/vgg_ttt/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```sh
python3 evaluation/eth3d_scene_depth/evaluate_MUXIC500.py --model vgg_ttt
```

Evaluation uses three views per scene across five public ETH3D scenes. The mean per-image AbsRel after median scale alignment was **0.075265** on C500 and **0.075412** on A100. [Evaluation](../../../../evaluation/eth3d_scene_depth)
