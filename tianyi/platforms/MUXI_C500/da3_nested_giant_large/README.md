# Depth Anything 3 Nested Giant–Large 1.1 on MetaX C500

This Depth Anything 3 checkpoint uses nested giant and large networks to estimate depth in metres from a single RGB image. C500 uses the same author pipeline as A100 with BF16 autocast and upper-bound resizing at resolution 504. [Published checkpoint](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/b2359bdf726fb44ef62acca04d629dcf158053e7)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned checkpoint from Hugging Face and writes a two-dimensional NumPy array. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/da3_nested_giant_large/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/da3_nested_giant_large/run.sh \
  --image /workspace/tianyi/models/da3_nested_giant_large/castle.jpg \
  --output /outputs/depth.npy
```

## Evaluation

The evaluator uses the first 100 frames of the official NYUv2 test split. It compares native metric depths to the raw Kinect reference across each full frame. Mean AbsRel was **0.099272** on C500 and **0.099321** on A100. [NYUv2 evaluation](../../../../evaluation/nyuv2_metric_depth/README.md)

```sh
python3 -m evaluation.nyuv2_metric_depth.evaluate_MUXIC500 --model da3_nested_giant_large
```
