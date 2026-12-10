# Diffusers Canny ControlNet SDXL

Use a white-on-black edge map and a caption to generate a 768 × 576 image. The single-A100 run used 20 DPM-Solver multistep iterations, CFG 7.5 and control strength 1. [ControlNet weights](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0/tree/eb115a19a10d14909256db740ed109532ab1483c) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

Example input · [edges.png](edges.png)

```sh
bash tianyi/models/diffusers_canny_sdxl/run.sh --image /workspace/tianyi/models/diffusers_canny_sdxl/edges.png --prompt "A wooden bench in a park" --seed 42 --output /outputs/cyclist.png
python3 evaluation/coco_person_control/evaluate.py --model diffusers_canny_sdxl
```

Across 100 COCO validation images, the mean RGB-caption CLIP cosine was **0.251847** and the mean one-pixel Canny edge F1 was **0.672783**. [Evaluation](../../../evaluation/coco_person_control)
