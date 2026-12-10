# AnySplat camera poses

Estimate camera intrinsics and world-to-camera poses from ordered images on one A100. The pose path uses the released AnySplat weights, BF16 autocast for view aggregation and FP32 for the camera head. [Checkpoint](https://huggingface.co/lhjiang/anysplat/tree/d2e8c343672646041ad4ea518184968f94362f01) · [Source](https://github.com/Sage-PhysicalAI/AnySplat/tree/5f5e208a7dd57d52e43ea0d553a95eab526e8775)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
tianyi/models/anysplat/run.sh --images /workspace/tianyi/models/anysplat/kitchen-00.jpg /workspace/tianyi/models/anysplat/kitchen-08.jpg --output /outputs/poses.npz
```

The evaluation uses slots 0, 2, 4 and 6 from each of the first ten frozen CO3D scenes. The author's relative-pose evaluator scored 60 pairs and returned a mean scene AUC@30° of **0.9183333333333333**. [CO3D scene selection](../../../evaluation/co3d_pose/scenes.json)

```sh
python3 -m evaluation.co3d_anysplat.evaluate
```
