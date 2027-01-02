# OpenPose T2I Adapter for SDXL on MetaX C500

[TencentARC’s adapter](https://huggingface.co/TencentARC/t2i-adapter-openpose-sdxl-1.0/tree/f90998885600ed3627cedc305316edff47b8b03f)
guides [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
with a pose map. The [A100 configuration](../../../models/t2i_adapter_openpose_sdxl/config.json)
uses FP16 weights, 20 steps, guidance 5 and adapter scale 0.8 throughout sampling.
C500 tiles the CLIP-G and UNet projections in FP16. The adapter receives
the same pose map and conditioning scale as the A100 pipeline.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads the base model and adapter.

Example input · [pose.png](../../../models/t2i_adapter_openpose_sdxl/pose.png)

```sh
bash tianyi/platforms/MUXI_C500/t2i_adapter_openpose_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_openpose_sdxl/pose.png \
  --prompt 'A full-body photo of a person standing with arms slightly out' \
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
