# TencentARC T2I Adapter Zoe Depth SDXL on Ascend 910B

The runner downloads the [adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-zoe-sdxl-1.0) and [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0). Lighter areas in the depth map are closer to the camera.

```bash
tianyi/platforms/Ascend_910B/t2i_adapter_zoe_sdxl/run.sh \
    --image /workspace/tianyi/models/t2i_adapter_zoe_sdxl/room-depth-control.png \
    --prompt "A blue box in a small room" --seed 42 --output /outputs/room.png
```

Evaluate the 15 [synthetic scenes](../../../../evaluation/synthetic_depth/) with [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf).

```bash
python3 -m evaluation.synthetic_depth.evaluate_ascend910b --model t2i_adapter_zoe_sdxl
```
