# Xinsir ControlNet Union SDXL on Ascend 910B

Use a grayscale depth map with Xinsir [ControlNet Union](https://huggingface.co/xinsir/controlnet-union-sdxl-1.0) and [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). The depth control mode is 1.

```bash
bash tianyi/platforms/Ascend_910B/xinsir_union_sdxl/run.sh \
    --image /workspace/tianyi/models/xinsir_union_sdxl/room-depth-control.png \
    --prompt "A blue box in a small room" --seed 42 --output /outputs/xinsir.png
```

The evaluator builds depth maps from [100 COCO photos](../../../../evaluation/coco_person_control/) with [MiDaS](https://huggingface.co/Intel/dpt-hybrid-midas). Mean CLIP cosine was 0.255487.

```bash
python3 -m evaluation.coco_person_control.evaluate_ascend910b --model xinsir_union_sdxl
```
