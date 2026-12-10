# TencentARC T2I Adapter OpenPose SDXL

Generate an image from a pose map and caption with the [TencentARC adapter](https://huggingface.co/TencentARC/t2i-adapter-openpose-sdxl-1.0/tree/f90998885600ed3627cedc305316edff47b8b03f) on [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

Example input · [pose.png](pose.png)

```bash
bash tianyi/models/t2i_adapter_openpose_sdxl/run.sh --image /workspace/tianyi/models/t2i_adapter_openpose_sdxl/pose.png \
    --prompt "A full-body photo of a person standing with arms slightly out" --seed 42 --output /outputs/pose.png
```

```bash
python3 evaluation/coco_openpose/evaluate.py --model t2i_adapter_openpose_sdxl
```

The archived single-A100 run used 512 × 512 outputs, 20 steps, guidance 5, adapter scale 0.8 and a CUDA random generator. Mean OKS was **0.1094577760** across the [100 COCO val2014 pose conditions](../../../evaluation/coco_openpose/).
