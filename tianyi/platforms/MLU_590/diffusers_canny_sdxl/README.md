# Diffusers Canny ControlNet SDXL on MLU590

Use a Canny edge map and a caption to generate a 768 × 576 image. The MLU590 port uses the A100 run's SDXL base, FP16 ControlNet, 20 DPM-Solver multistep iterations, CFG 7.5 and control strength 1. [ControlNet weights](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0/tree/eb115a19a10d14909256db740ed109532ab1483c) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

## Inference

Run from the repository root with the shared MLU590 image.

Example input · [edges.png](../../../models/diffusers_canny_sdxl/edges.png)

```sh
bash tianyi/platforms/MLU_590/diffusers_canny_sdxl/run.sh \
  --image /workspace/tianyi/models/diffusers_canny_sdxl/edges.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/cyclist.png
```

## Evaluation

The evaluation uses 100 official COCO validation photos and captions. FP32 CLIP scores caption agreement on MLU590, and OpenCV measures one-pixel-tolerant edge F1. The archived MLU590 run recorded **CLIP cosine 0.253514** and **edge F1 0.693519**. [Reference protocol](../../../../evaluation/coco_person_control/README.md)

```sh
python3 evaluation/coco_person_control/evaluate_MLU590.py --model diffusers_canny_sdxl
```
