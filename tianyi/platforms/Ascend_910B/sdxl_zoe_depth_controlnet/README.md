# SDXL ZoeDepth ControlNet on Ascend 910B

The runner downloads [SargeZT ControlNet](https://huggingface.co/SargeZT/controlnet-v1e-sdxl-depth) and [SDXL Base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0). Use a depth map with brighter pixels for nearer objects.

```bash
tianyi/platforms/Ascend_910B/sdxl_zoe_depth_controlnet/run.sh \
    --image /workspace/tianyi/models/sdxl_zoe_depth_controlnet/room-depth-control.png \
    --prompt "A blue box in a small room" --seed 1775 --output /outputs/room.png
```

[Evaluate on 15 synthetic scenes](../../../../evaluation/synthetic_depth/README.md#ascend-910b)
