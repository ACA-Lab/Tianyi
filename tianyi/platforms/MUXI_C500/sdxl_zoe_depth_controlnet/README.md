# SDXL ZoeDepth ControlNet on MetaX C500

[SargeZT's ControlNet](https://huggingface.co/SargeZT/controlnet-v1e-sdxl-depth) guides [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) with a depth map and a caption. Use a ZoeDepth map with bright foreground objects and a dark background. The pipeline downloads both checkpoints on first use.

Example input · [room-depth-control.png](../../../models/sdxl_zoe_depth_controlnet/room-depth-control.png)

```bash
bash tianyi/platforms/MUXI_C500/sdxl_zoe_depth_controlnet/run.sh \
  --image /workspace/tianyi/models/sdxl_zoe_depth_controlnet/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 1775 --output /outputs/room.png
```

The pipeline writes `outputs/room.png`. It uses the A100 sampling settings of 1024 × 1024, FP32, 30 Euler steps, guidance 7.5 and ControlNet scale 1.0.

Run the [15-scene evaluation](../../../../evaluation/synthetic_depth/README.md) to measure how closely generated images follow the input depth maps.

```bash
python3 -m evaluation.synthetic_depth.evaluate_MUXIC500
```
