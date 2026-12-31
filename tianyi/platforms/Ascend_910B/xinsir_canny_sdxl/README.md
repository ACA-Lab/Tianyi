# Xinsir Canny ControlNet SDXL on Ascend 910B

Guide [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) with a white-on-black edge map and the Xinsir [Canny ControlNet](https://huggingface.co/xinsir/controlnet-canny-sdxl-1.0).

```bash
bash tianyi/platforms/Ascend_910B/xinsir_canny_sdxl/run.sh \
    --image /workspace/tianyi/models/xinsir_canny_sdxl/edges.png \
    --prompt "A wooden bench in a park" --seed 42 --output /outputs/xinsir.png
```

The evaluator extracts edges from [100 COCO photos](../../../../evaluation/coco_person_control/). Mean CLIP cosine was 0.253110 and edge F1 was 0.757684 at one-pixel tolerance.

```bash
python3 -m evaluation.coco_person_control.evaluate_ascend910b --model xinsir_canny_sdxl
```
