# Xinsir ControlNet Union SDXL

Generate a 768 × 576 image from a caption and relative depth map. The recorded run used the six-mode Union checkpoint with depth mode 1, 20 DPM-Solver multistep iterations, CFG 6.5 and control strength 0.8. Inference used one A100 with CPU model offload and CPU noise generation. [Union weights](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/tree/801a4a3fa3d4c936f4feea95b98607bc6726f80c) · [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/47cd5302d866fa60cf8fb81f0e34d42e38f6100c)

Example input · [room-depth-control.png](room-depth-control.png)

```sh
bash tianyi/models/xinsir_union_sdxl/run.sh --image /workspace/tianyi/models/xinsir_union_sdxl/room-depth-control.png --prompt "A blue box in a small room" --seed 42 --output /outputs/cyclist.png
python3 evaluation/coco_person_control/evaluate.py --model xinsir_union_sdxl
```

The mean RGB-caption CLIP cosine on 100 COCO validation photographs was **0.2575640396773815**. Each image used its corresponding DPT-Hybrid MiDaS depth estimate. [Evaluation](../../../evaluation/coco_person_control)
