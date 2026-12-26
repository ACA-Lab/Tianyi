# ControlNet 1.1 Depth on MLU590

[ControlNet 1.1 Depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth/tree/539f99181d33db39cf1af2e517cd8056785f0a87) uses relative depth to keep foreground and background objects in place.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [room-depth-control.png](../../../models/controlnet_sd15_depth_coco25/room-depth-control.png)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_depth_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_depth_coco25/room-depth-control.png \
  --prompt 'A sunlit room with oak floors.' \
  --seed 42 --output /outputs/controlnet_sd15_depth_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It runs Depth Anything V2 on each source and output, then measures Spearman correlation between the 128 × 128 depth maps.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_depth_coco25
```

The recorded means were **0.95877** on MLU590 and **0.92314** on A100.
See `outputs/controlnet_sd15_depth_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
