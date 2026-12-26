# SargeZT SDXL ZoeDepth ControlNet on MLU590

[SargeZT's ControlNet](https://huggingface.co/SargeZT/controlnet-v1e-sdxl-depth/tree/9adc48d52459bd0d40d5c3ecd18d090f45f284b5) uses relative depth to guide the layout of an [SDXL 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0) image. Nearby objects should appear brighter in the depth map. Both checkpoints download on first use.

## Inference

From the repository root, pass a depth map and a caption. The pipeline runs in FP32 at 1024 × 1024 with 30 Euler steps, guidance 7.5 and ControlNet scale 1.0.

Example input · [room-depth-control.png](../../../models/sdxl_zoe_depth_controlnet/room-depth-control.png)

```bash
bash tianyi/platforms/MLU_590/sdxl_zoe_depth_controlnet/run.sh \
  --image /workspace/tianyi/models/sdxl_zoe_depth_controlnet/room-depth-control.png \
  --prompt 'A blue box in a small room' \
  --seed 1775 --output /outputs/room.png
```

## Evaluation

Both platforms use the same 15 [ZoeDepth N](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96) maps. For an empty cache, render the scenes and annotate them once on A100.

```bash
TIANYI_OUTPUT_DIR="${HF_HOME:-$HOME/.cache/huggingface}/tianyi/synthetic_depth" \
    bash scripts/run_a100.sh a100-cu124-zoedepth python -m evaluation.synthetic_depth.prepare_zoe
```

Share the cache or copy the 15 `*_zoe_depth.png` files to `$HF_HOME/tianyi/synthetic_depth/conditions/` on the MLU host. Run the benchmark there.

```bash
python3 evaluation/synthetic_depth/evaluate_MLU590.py --model sdxl_zoe_depth_controlnet
```

The evaluator checks the input hashes, generates one image per scene with seeds 1775–1789 and estimates depth with [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf). Mean foreground Spearman correlation with the input maps was **0.24880487** on MLU590 and **0.24680809** on A100.
