# Diffusers Canny ControlNet SDXL on Ascend 910B

[ControlNet](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0) guides SDXL with a white-on-black edge map and a caption.

```bash
bash tianyi/platforms/Ascend_910B/diffusers_canny_sdxl/run.sh --image /workspace/tianyi/models/diffusers_canny_sdxl/edges.png --prompt "A wooden bench in a park" --seed 42 --output /outputs/bench.png
```

Measure CLIP similarity and edge F1 on [100 COCO images](../../../../evaluation/coco_person_control/). The evaluator computes the Canny maps locally.

```bash
python3 -m evaluation.coco_person_control.evaluate_ascend910b --model diffusers_canny_sdxl
```
