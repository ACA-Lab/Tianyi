# TencentARC T2I Adapter OpenPose SDXL on Ascend 910B

The first run downloads the [OpenPose adapter](https://huggingface.co/TencentARC/t2i-adapter-openpose-sdxl-1.0/tree/f90998885600ed3627cedc305316edff47b8b03f) and [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

```bash
bash tianyi/platforms/Ascend_910B/t2i_adapter_openpose_sdxl/run.sh \
    --image /workspace/tianyi/models/t2i_adapter_openpose_sdxl/pose.png \
    --prompt "A full-body photo of a person standing with arms slightly out" \
    --seed 42 --output /outputs/pose.png
```

```bash
python3 -m evaluation.coco_openpose.evaluate_ascend910b --model t2i_adapter_openpose_sdxl
```

Evaluation downloads the [COCO val2014 annotations](https://cocodataset.org/#download) and [Detectron2 keypoint detector](https://github.com/facebookresearch/detectron2/blob/v0.6/MODEL_ZOO.md). Mean OKS on the same 100 poses was **0.106276** on 910B and **0.109458** on A100.
