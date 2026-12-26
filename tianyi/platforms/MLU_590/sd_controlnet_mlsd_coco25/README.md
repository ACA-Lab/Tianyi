# SD ControlNet MLSD on MLU590

[SD ControlNet MLSD](https://huggingface.co/lllyasviel/sd-controlnet-mlsd/tree/456fc1af4dc8f7d5fa6c949c5040d3828a24e3ad) follows straight line segments to preserve perspective and architectural details.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [room-lines.png](../../../models/sd_controlnet_mlsd_coco25/room-lines.png)

```bash
tianyi/platforms/MLU_590/sd_controlnet_mlsd_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_mlsd_coco25/room-lines.png \
  --prompt 'A sunlit room with a sofa below a window.' \
  --seed 42 --output /outputs/sd_controlnet_mlsd_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It extracts straight lines with MLSD and measures line F1 with a two-pixel tolerance.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model sd_controlnet_mlsd_coco25
```

The recorded means were **0.43230** on MLU590 and **0.41843** on A100.
See `outputs/sd_controlnet_mlsd_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
