# ControlNet 1.1 Canny on MLU590

[ControlNet 1.1 Canny](https://huggingface.co/lllyasviel/control_v11p_sd15_canny/tree/115a470d547982438f70198e353a921996e2e819) follows the contours of a Canny edge map when drawing the scene in the prompt.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [canny.png](../../../models/controlnet_v11p_sd15_canny/canny.png)

```bash
tianyi/platforms/MLU_590/controlnet_v11p_sd15_canny/run.sh \
  --image /workspace/tianyi/models/controlnet_v11p_sd15_canny/canny.png \
  --prompt 'A wooden bench in a sunny park.' \
  --seed 42 --output /outputs/controlnet_v11p_sd15_canny/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It extracts Canny edges with thresholds 100 and 200 and measures edge F1 with a two-pixel tolerance.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_v11p_sd15_canny
```

The recorded means were **0.75642** on MLU590 and **0.73106** on A100.
See `outputs/controlnet_v11p_sd15_canny/coco-control-mlu590/result.json` for the mean and per-image scores.
