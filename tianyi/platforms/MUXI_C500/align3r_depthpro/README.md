# Align3R Depth Pro on MetaX C500

[Align3R](https://github.com/jiah-cloud/Align3R) combines two RGB views with
depth estimates from [Apple Depth Pro](https://github.com/apple/ml-depth-pro).
It predicts a 3D point and confidence for each pixel in both 224 × 224 views.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned render
node. The first run downloads
the [Align3R weights](https://huggingface.co/cyun9286/Align3R_DepthPro_ViTLarge_BaseDecoder_512_dpt)
and the Depth Pro checkpoint.

Example inputs · [kitchen-00.jpg](../../../models/align3r_depthpro/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/align3r_depthpro/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/align3r_depthpro/run.sh \
  --first /workspace/tianyi/models/align3r_depthpro/kitchen-00.jpg \
  --second /workspace/tianyi/models/align3r_depthpro/kitchen-08.jpg \
  --output /outputs/points.npz
```

The archive contains `points` and `confidence` arrays in input order.

## Evaluation

The [7-Scenes evaluation](../../../../evaluation/seven_scenes_valid_depth/README.md)
compares two predicted point maps with valid Kinect depths on Chess sequence 03.

```sh
python3 -m evaluation.seven_scenes_valid_depth.evaluate_MUXIC500 --model align3r_depthpro
```
