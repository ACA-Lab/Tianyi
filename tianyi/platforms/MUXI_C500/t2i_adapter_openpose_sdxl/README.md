# OpenPose T2I Adapter for SDXL on MetaX C500

[TencentARC’s adapter](https://huggingface.co/TencentARC/t2i-adapter-openpose-sdxl-1.0/tree/f90998885600ed3627cedc305316edff47b8b03f)
guides [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
with a pose map. The [A100 configuration](../../../models/t2i_adapter_openpose_sdxl/config.json)
uses FP16 weights, 20 steps, guidance 5 and adapter scale 0.8 throughout sampling.
C500 rounds the UNet group statistics to FP16 and applies convolution biases
after the projection.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Save a 512 × 512 RGB pose
map as `inputs/pose.png`. The launcher downloads the base model and adapter.

```sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_openpose_sdxl/run.sh \
  --image inputs/pose.png --prompt 'full-body photo of one person' \
  --seed 42 --output /outputs/pose.png
```

## Evaluation

[COCO OpenPose](../../../../evaluation/coco_openpose/README.md) renders 100
pose maps from the val2014 keypoints. Keypoint R-CNN runs on the CPU and
scores each generated person against the target pose. Images without a
detection contribute zero to the mean object keypoint similarity (OKS).

```sh
python3 -m evaluation.coco_openpose.evaluate_MUXIC500 --model t2i_adapter_openpose_sdxl
```
