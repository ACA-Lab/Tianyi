# VGG-T³ on MLU590

VGG-T³ predicts depth, 3D points and cameras from ordered views. The launcher
uses the author's checkpoint, BF16 autocast and one test-time update.
[Checkpoint](https://huggingface.co/nvidia/vgg-ttt/tree/2bd0869b45f919791e80cda723925be2f030fe02) · [Author source](https://github.com/nv-dvl/vgg-ttt/tree/5b2d02d0598da9544e1dfa3b13a24ba09257a07f)

## Inference

Example inputs · [kitchen-00.jpg](../../../models/vgg_ttt/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/vgg_ttt/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/vgg_ttt/run.sh \
  --images /workspace/tianyi/models/vgg_ttt/kitchen-00.jpg \
           /workspace/tianyi/models/vgg_ttt/kitchen-08.jpg \
  --output /outputs/scene.npz
```

## Evaluation

```sh
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model vgg_ttt
```

The evaluator uses three views from each of five ETH3D scenes and reports
AbsRel after fitting one median scale per scene.
[ETH3D evaluation](../../../../evaluation/eth3d_scene_depth/README.md)
