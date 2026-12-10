# SargeZT SDXL ZoeDepth ControlNet

Generate an image from a ZoeDepth condition and a caption. Use light values for near objects and dark values for distant objects. [ControlNet checkpoint](https://huggingface.co/SargeZT/controlnet-v1e-sdxl-depth/tree/9adc48d52459bd0d40d5c3ecd18d090f45f284b5) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)

Example input · [room-depth-control.png](room-depth-control.png)

```bash
bash tianyi/models/sdxl_zoe_depth_controlnet/run.sh --image /workspace/tianyi/models/sdxl_zoe_depth_controlnet/room-depth-control.png \
    --prompt "A blue box in a small room" --seed 1775 --output /outputs/room.png
```

```bash
python3 evaluation/synthetic_depth/evaluate.py --model sdxl_zoe_depth_controlnet
```

The archived run used one A100 in FP32, with 1024 × 1024 images, 30 Euler steps and guidance 7.5. The evaluation uses ZoeDepth N to annotate 15 authored RGB scenes. Depth Anything V2 estimates depth from the generated images. Mean foreground Spearman correlation against the ZoeDepth conditions was **0.24680809**. The score measures depth adherence on the 15 synthetic scenes. [ZoeDepth N weights](https://huggingface.co/lllyasviel/Annotators/tree/982e7edaec38759d914a963c48c4726685de7d96)
