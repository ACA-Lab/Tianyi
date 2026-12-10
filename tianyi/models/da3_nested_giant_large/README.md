# Depth Anything 3 Nested Giant-Large 1.1

Predict metric depth from one RGB image using DA3's nested giant and metric large networks. The author pipeline uses its upper-bound resize with a processing resolution of 504. The output is the native depth array in metres. [Checkpoint and model card](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/b2359bdf726fb44ef62acca04d629dcf158053e7)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/da3_nested_giant_large/run.sh --image /workspace/tianyi/models/da3_nested_giant_large/castle.jpg --output /outputs/depth.npy
python3 evaluation/nyuv2_metric_depth/evaluate.py --model da3_nested_giant_large
```

On one A100, the first 100 official NYUv2 test frames gave mean AbsRel **0.09932131833624493**, RMSE **0.3579366840160679 m**, and δ₁ **0.8881844675250998**. [Evaluation protocol](../../../evaluation/nyuv2_metric_depth/README.md)

The published image uses the author’s PyTorch SwiGLU implementation. The original Torch 2.6 run recorded the checkpoint and predictions but did not report whether optional xFormers kernels were installed.
