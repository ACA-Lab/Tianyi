# HunyuanWorld-Mirror on MLU590

HunyuanWorld-Mirror estimates depth, points, normals and cameras from ordered
RGB views. The launcher uses the author's checkpoint and BF16 inference with
FP32 prediction heads. [Checkpoint](https://huggingface.co/tencent/HunyuanWorld-Mirror/tree/5574b7b0d5ac9d80e8a92976222370a0d20a57a0) · [Author license](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror/blob/c61300e47ce06db2f02c8e2551aae68be7ae3a0b/License.txt)

## Inference

```sh
bash tianyi/platforms/MLU_590/hunyuanworld_mirror/run.sh --images /outputs/view1.png /outputs/view2.png --output /outputs/scene.npz
```

The NPZ contains per-view geometry, camera parameters and confidence maps.

## Evaluation

```sh
python3 evaluation/eth3d_scene_depth/evaluate_MLU590.py --model hunyuanworld_mirror
```

The evaluator uses 15 ETH3D views and reports AbsRel after median-scale
alignment within each scene. [ETH3D evaluation](../../../../evaluation/eth3d_scene_depth/README.md)
