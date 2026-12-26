# ControlNet 1.1 NormalBae on MLU590

[ControlNet 1.1 NormalBae](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae/tree/cb7296e6587a219068e9d65864e38729cd862aa8) uses surface normals to guide the shape and orientation of objects.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 30 UniPC steps and CFG 7.

Example input · [mug-normals.png](../../../models/controlnet_sd15_normalbae_coco25/mug-normals.png)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_normalbae_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_normalbae_coco25/mug-normals.png \
  --prompt 'A blue ceramic mug.' \
  --seed 42 --output /outputs/controlnet_sd15_normalbae_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It runs NormalBae on the CPU and averages cosine similarity over valid surface normals in the source and generated images.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_normalbae_coco25
```

The recorded means were **0.90555** on MLU590 and **0.89566** on A100.
See `outputs/controlnet_sd15_normalbae_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
