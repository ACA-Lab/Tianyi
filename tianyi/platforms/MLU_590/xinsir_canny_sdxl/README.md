# Xinsir Canny ControlNet SDXL on MLU590

This ControlNet conditions SDXL on a caption and Canny edges. The shared pipeline runs in FP16 at 768 × 576 with 20 DPM-Solver multistep iterations, CFG 7.5 and control strength 1, matching the A100 evaluation. [ControlNet weights](https://huggingface.co/xinsir/controlnet-canny-sdxl-1.0/tree/1271357eda52d54b857c650cacb5b51144643ccb) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

## Inference

Run from the repository root with the shared MLU590 image.

Example input · [edges.png](../../../models/xinsir_canny_sdxl/edges.png)

```sh
bash tianyi/platforms/MLU_590/xinsir_canny_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_canny_sdxl/edges.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/cyclist.png
```

## Evaluation

The evaluation regenerates the Canny conditions for 100 official COCO validation images. It runs FP32 CLIP on MLU590 for caption agreement and measures one-pixel-tolerant Canny edge F1. The archived MLU590 scores were **CLIP cosine 0.252115** and **edge F1 0.753961**. [Reference protocol](../../../../evaluation/coco_person_control/README.md)

```sh
python3 evaluation/coco_person_control/evaluate_MLU590.py --model xinsir_canny_sdxl
```
