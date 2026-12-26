# ControlNet 1.1 Lineart on MLU590

[ControlNet 1.1 Lineart](https://huggingface.co/lllyasviel/control_v11p_sd15_lineart/tree/8a158f547e031c5b8fbca19ead09a74767ff4db0) turns line drawings into images while following the outlines of the subject.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [drawing.png](../../../models/controlnet_sd15_lineart_coco25/drawing.png)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_lineart_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_lineart_coco25/drawing.png \
  --prompt 'A wooden bench in a park in autumn.' \
  --seed 42 --output /outputs/controlnet_sd15_lineart_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It extracts fine line art from both images and measures F1 on bright strokes with a two-pixel tolerance.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_lineart_coco25
```

The recorded means were **0.61758** on MLU590 and **0.63352** on A100.
See `outputs/controlnet_sd15_lineart_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
