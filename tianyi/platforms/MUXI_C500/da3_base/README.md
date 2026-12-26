# Depth Anything 3 Base on MetaX C500

Depth Anything 3 Base predicts a relative depth map from a single RGB image. The C500 launcher reuses the A100 inference code, the author's upper-bound resize at resolution 392, and the default BF16 autocast. The output is a two-dimensional NumPy array of floating-point depths. [Published checkpoint](https://huggingface.co/depth-anything/DA3-BASE/tree/f4a6c9b3c95e41c82048423d3493a81ec3fa810e)

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned weights from Hugging Face on the first run. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [castle.jpg](../../../models/da3_base/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/da3_base/run.sh \
  --image /workspace/tianyi/models/da3_base/castle.jpg --output /outputs/depth.npy
```

## Evaluation

The evaluator measures absolute relative error after median scaling on 100 fixed NYUv2 frames. The mean was **0.087088** on C500 and **0.087076** on A100. Lower is better. [NYUv2 evaluation](../../../../evaluation/nyuv2_relative_depth/README.md)

```sh
python3 -m evaluation.nyuv2_relative_depth.evaluate_MUXIC500 --model da3_base
```
