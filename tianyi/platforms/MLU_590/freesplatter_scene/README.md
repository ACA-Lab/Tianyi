# FreeSplatter-S on MLU590

[FreeSplatter-S](https://github.com/TencentARC/FreeSplatter/tree/70ef1ff0a8b618d80aab6eaad3cc580536da2ece) estimates camera poses and focal lengths from two views of a scene. The first run downloads the [scene checkpoint](https://huggingface.co/TencentARC/FreeSplatter/tree/728fad7e13bad72d7a47407be523fdb571832e08) from Hugging Face. On MLU590, FP32 batched matrix multiplication and softmax replace xFormers attention.

## Inference

Each view is center-cropped to a square and resized to 512 × 512. The output contains two camera-to-world matrices, focal lengths and the seed.

Example inputs · [kitchen-00.jpg](../../../models/freesplatter_scene/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/freesplatter_scene/kitchen-08.jpg)

```bash
bash tianyi/platforms/MLU_590/freesplatter_scene/run.sh \
  --images /workspace/tianyi/models/freesplatter_scene/kitchen-00.jpg \
           /workspace/tianyi/models/freesplatter_scene/kitchen-08.jpg \
  --output /outputs/poses.npz
```

## Evaluation

```bash
python3 evaluation/co3d_freesplatter/evaluate_MLU590.py --model freesplatter_scene
```

The benchmark downloads the [CO3D test data](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9) and pairs views 0 and 4 of each of the first ten scenes. Both platforms use seeds 42–51, 10 PnP iterations and FP32 with TF32 disabled. Relative pose AUC@20 was 0.659878 on MLU590 and 0.642987 on A100.
