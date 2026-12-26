# ControlNet 1.1 SoftEdge on MLU590

[ControlNet 1.1 SoftEdge](https://huggingface.co/lllyasviel/control_v11p_sd15_softedge/tree/b5bcad0c48e9b12f091968cf5eadbb89402d6bc9) uses a soft edge map to preserve outlines and fine contours.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

Example input · [soft-edges.png](../../../models/controlnet_sd15_softedge_coco25/soft-edges.png)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_softedge_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_softedge_coco25/soft-edges.png \
  --prompt 'A wooden bench in a sunny park.' \
  --seed 42 --output /outputs/controlnet_sd15_softedge_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It extracts HED edges, thresholds them above 128 and computes edge F1 with a two-pixel tolerance.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_softedge_coco25
```

The recorded means were **0.85128** on MLU590 and **0.85864** on A100.
See `outputs/controlnet_sd15_softedge_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
