# Xinsir SDXL ControlNet Union on MLU590

This port uses depth mode 1 of the six-mode Xinsir ControlNet Union to generate a 768 × 576 image from a caption and depth map. It follows the A100 settings with 20 DPM-Solver multistep iterations, CFG 6.5, control strength 0.8 and CPU-seeded noise. The pipeline moves each model component to the MLU when it is used. [ControlNet weights](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0/tree/801a4a3fa3d4c936f4feea95b98607bc6726f80c)

## Inference

Example input · [room-depth-control.png](../../../models/xinsir_union_sdxl/room-depth-control.png)

```bash
bash tianyi/platforms/MLU_590/xinsir_union_sdxl/run.sh \
  --image /workspace/tianyi/models/xinsir_union_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/cyclist.png
```

## Evaluation

```bash
python3 evaluation/coco_person_control/evaluate_MLU590.py --model xinsir_union_sdxl
```

The evaluator downloads 100 COCO images and captions, prepares MiDaS depth maps, and scores the generated images with CLIP. [Dataset and scoring](../../../../evaluation/coco_person_control/README.md)
