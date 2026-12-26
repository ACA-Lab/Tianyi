# TencentARC T2I Adapter Zoe Depth SDXL on MLU590

The [Zoe Depth adapter](https://huggingface.co/TencentARC/t2i-adapter-depth-zoe-sdxl-1.0/tree/b1e696d5a87bf32f7cd6e8f4e85372f833769720) guides [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) with a relative depth map. Use lighter shades for nearby objects and darker shades for the background. The first run downloads both checkpoints.

## Inference

Run from the repository root. The adapter uses FP16, 20 Euler steps, guidance 5.0 and adapter scale 0.8 at 512 × 512.

Example input · [room-depth-control.png](../../../models/t2i_adapter_zoe_sdxl/room-depth-control.png)

```bash
bash tianyi/platforms/MLU_590/t2i_adapter_zoe_sdxl/run.sh \
  --image /workspace/tianyi/models/t2i_adapter_zoe_sdxl/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 42 --output /outputs/scene.png
```

## Evaluation

```bash
python3 evaluation/synthetic_depth/evaluate_MLU590.py --model t2i_adapter_zoe_sdxl
```

The benchmark renders 15 depth maps and generates one image per scene with seeds 42–56. [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/5426e4f0f36572d16453bbda7a8389317b1bef99) estimates depth on the MLU. The mean foreground Spearman correlation was **0.53779946** on MLU590 and **0.53664331** on A100. See `outputs/MLU_590/t2i_adapter_zoe_sdxl/synthetic_depth15/metric_summary.json` for per-scene scores.
