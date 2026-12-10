# Diffusers ZoeDepth ControlNet SDXL

The single-A100 run generated 768 × 576 images from captions and ZoeDepth NK maps with 50 DPM-Solver Multistep iterations, guidance 7.5, and conditioning strength 0.55. [ControlNet](https://huggingface.co/diffusers/controlnet-zoe-depth-sdxl-1.0/tree/da3ed44922f9d6a0281d514cac7cc11a7555b076)

Example input · [room-depth-control.png](room-depth-control.png)

```sh
bash tianyi/models/diffusers_zoe_depth_sdxl/run.sh --image /workspace/tianyi/models/diffusers_zoe_depth_sdxl/room-depth-control.png --prompt "A blue box in a small room" --seed 42 --output /outputs/cyclist.png
python3 evaluation/coco_person_control/evaluate.py --model diffusers_zoe_depth_sdxl
```

Mean image-caption CLIP cosine was **0.2576846033334732** across the 100 archived COCO validation cases. The evaluator creates the depth maps with the ZoeDepth NK checkpoint and the reversed grayscale palette. [Evaluation](../../../evaluation/coco_person_control)
