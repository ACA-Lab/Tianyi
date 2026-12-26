# SD ControlNet Canny on MLU590

[SD ControlNet Canny](https://huggingface.co/lllyasviel/sd-controlnet-canny/tree/7f2f69197050967007f6bbd23ab5e52f0384162a) follows the contours of a Canny edge map when drawing the scene in the prompt.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Save a Canny map with white edges on black as `outputs/canny.png`. The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

```bash
tianyi/platforms/MLU_590/sd_controlnet_canny_coco25/run.sh \
  --image /outputs/canny.png --prompt "a red bicycle against a brick wall" \
  --seed 42 --output /outputs/sd_controlnet_canny_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It extracts Canny edges with thresholds 100 and 200 and measures edge F1 with a two-pixel tolerance.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model sd_controlnet_canny_coco25
```

The recorded means were **0.75364** on MLU590 and **0.72784** on A100.
See `outputs/sd_controlnet_canny_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
