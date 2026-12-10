# Thibaud OpenPose ControlNet SDXL

Generate an image from a colored pose map and caption. The launcher fetches the [ControlNet checkpoint](https://huggingface.co/thibaud/controlnet-openpose-sdxl-1.0/tree/1db673ed3dad75181fcf2e24f827597fe34e97b7) and [SDXL 1.0 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0).

Example input · [pose.png](pose.png)

```bash
bash tianyi/models/thibaud_openpose_sdxl/run.sh --image /workspace/tianyi/models/thibaud_openpose_sdxl/pose.png \
    --prompt "A full-body photo of a person standing with arms slightly out" --seed 42 --output /outputs/pose.png
```

```bash
python3 evaluation/coco_openpose/evaluate.py --model thibaud_openpose_sdxl
```

The archived single-A100 run used 1024 × 1024 outputs, 25 steps, guidance 5, and a CPU random generator. Mean OKS was **0.3583492844** across the [100 COCO val2014 pose conditions](../../../evaluation/coco_openpose/).
