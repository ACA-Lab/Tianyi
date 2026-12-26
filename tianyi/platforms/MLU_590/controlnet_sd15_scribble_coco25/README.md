# ControlNet 1.1 Scribble on MLU590

[ControlNet 1.1 Scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble/tree/3564ec7b87dd706d5fc760d21c9e90bb160d1e9f) uses sparse strokes to place objects and lets the prompt supply their appearance.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [sailboat.png](../../../models/controlnet_sd15_scribble_coco25/sailboat.png)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_scribble_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_scribble_coco25/sailboat.png \
  --prompt 'A blue sailboat on a calm sea.' \
  --seed 42 --output /outputs/controlnet_sd15_scribble_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It runs HED in scribble mode and compares the strokes with a two-pixel tolerance using F1.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_scribble_coco25
```

The recorded means were **0.65439** on MLU590 and **0.62542** on A100.
See `outputs/controlnet_sd15_scribble_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
