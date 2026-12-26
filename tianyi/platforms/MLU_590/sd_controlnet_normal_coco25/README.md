# SD ControlNet Normal on MLU590

[SD ControlNet Normal](https://huggingface.co/lllyasviel/sd-controlnet-normal/tree/1cbed9b3ca84422e4a2f23c14b9f5a114742b31d) uses surface normals derived from depth to guide the shape of objects.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [mug-normals.png](../../../models/sd_controlnet_normal_coco25/mug-normals.png)

```bash
tianyi/platforms/MLU_590/sd_controlnet_normal_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_normal_coco25/mug-normals.png \
  --prompt 'A blue ceramic mug.' \
  --seed 42 --output /outputs/sd_controlnet_normal_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It derives normals from DPT Hybrid depth and measures mean cosine similarity over valid pixels.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model sd_controlnet_normal_coco25
```

The recorded means were **0.81325** on MLU590 and **0.80787** on A100.
See `outputs/sd_controlnet_normal_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
