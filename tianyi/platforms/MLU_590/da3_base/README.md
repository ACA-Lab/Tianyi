# Depth Anything 3 Base

[DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE) predicts relative
depth from one image. This entry downloads the base checkpoint from Hugging
Face and runs the model with BF16 autocast and a processing resolution of 392.

## Inference

Run with an image under the repository. The output is a NumPy depth map.

Example input · [castle.jpg](../../../models/da3_base/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/da3_base/run.sh \
  --image /workspace/tianyi/models/da3_base/castle.jpg --output /outputs/depth.npy
```

## Evaluation

```bash
python3 evaluation/nyuv2_relative_depth/evaluate_MLU590.py --model da3_base
```

The evaluator downloads the registered NYUv2 data and uses the A100
benchmark's 100 RGB images, Eigen crop and per-image median alignment.
