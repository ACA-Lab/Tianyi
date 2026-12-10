# VGG-T³

Estimate scene geometry from multiple RGB images with one test-time update. The NPZ contains depth, camera poses, intrinsics, point maps and confidence. The full checkpoint supplies all model parameters, including the VGGT initialization. [Checkpoint](https://huggingface.co/nvidia/vgg-ttt/tree/2bd0869b45f919791e80cda723925be2f030fe02) · [Author implementation and research license](https://github.com/nv-dvl/vgg-ttt/tree/5b2d02d0598da9544e1dfa3b13a24ba09257a07f)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/vgg_ttt/run.sh --images /workspace/tianyi/models/vgg_ttt/kitchen-00.jpg /workspace/tianyi/models/vgg_ttt/kitchen-08.jpg --output /outputs/scene.npz
python3 evaluation/eth3d_scene_depth/evaluate.py --model vgg_ttt
```

On one A100, the recorded mean scene-scale-aligned AbsRel was **0.07541202834496895** over three views from each of five ETH3D scenes. [Evaluation](../../../evaluation/eth3d_scene_depth/README.md)
