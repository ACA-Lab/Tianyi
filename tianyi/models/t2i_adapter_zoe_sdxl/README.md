# TencentARC T2I Adapter Zoe Depth SDXL

Generate images from a relative depth map and caption with the [TencentARC adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-zoe-sdxl-1.0/tree/b1e696d5a87bf32f7cd6e8f4e85372f833769720) and [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0). Use light values for near objects and dark values for distant objects.

Example input · [room-depth-control.png](room-depth-control.png)

```bash
bash tianyi/models/t2i_adapter_zoe_sdxl/run.sh --image /workspace/tianyi/models/t2i_adapter_zoe_sdxl/room-depth-control.png \
    --prompt "A blue box in a small room" --seed 42 --output /outputs/scene.png
```

```bash
python3 evaluation/synthetic_depth/evaluate.py
```

The archived run used one A100, FP16, 512 × 512 images, 20 Euler steps, guidance 5.0 and adapter scale 0.8. The evaluation renders 15 authored depth maps, generates one image per scene and scores each with [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99). Mean foreground Spearman correlation was **0.53664331**. This measures agreement with the relative depth layers on a synthetic fixture.
