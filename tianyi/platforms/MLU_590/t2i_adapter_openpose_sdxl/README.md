# TencentARC OpenPose T2I Adapter for SDXL on MLU590

The [OpenPose adapter](https://huggingface.co/TencentARC/t2i-adapter-openpose-sdxl-1.0/tree/f90998885600ed3627cedc305316edff47b8b03f) guides a person's pose with a skeleton image. A caption describes the scene. The first run downloads the adapter and [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

## Inference

Run from the repository root with a rendered pose map. The pipeline uses FP16, 20 Euler steps, guidance 5.0 and adapter scale 0.8 at 512 × 512.

Example input · [pose.png](../../../models/t2i_adapter_openpose_sdxl/pose.png)

```bash
bash tianyi/platforms/MLU_590/t2i_adapter_openpose_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_openpose_sdxl/pose.png \
  --prompt 'A full-body photo of a person standing with arms slightly out' \
  --seed 42 --output /outputs/pose.png
```

## Evaluation

```bash
python3 evaluation/coco_openpose/evaluate_MLU590.py --model t2i_adapter_openpose_sdxl
```

The [COCO val2014 benchmark](../../../../evaluation/coco_openpose) renders 100 pose maps from the keypoint annotations and generates one image per map with seeds 42–141. Detectron2 runs on CPU and selects the person with the highest object keypoint similarity (OKS). Undetected poses score zero. Mean OKS was **0.10409021** on MLU590 and **0.10945778** on A100.
