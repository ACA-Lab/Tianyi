# ControlNet 1.1 Segmentation on MLU590

[ControlNet 1.1 Segmentation](https://huggingface.co/lllyasviel/control_v11p_sd15_seg/tree/210682041b41097834006a910b8773f423343900) uses a semantic map to place objects by class and region.
The runner downloads the ControlNet weights from Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

The runner uses this map directly.
Run from the repository root to generate a 512 × 512 image with 20 UniPC steps and CFG 7.

For your own maps, use the [ADE20K palette](../../../../evaluation/coco_control/ade20k_palette.json).

Example input · [mug-regions.png](../../../models/controlnet_sd15_seg_coco25/mug-regions.png)

```bash
tianyi/platforms/MLU_590/controlnet_sd15_seg_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_seg_coco25/mug-regions.png \
  --prompt 'A ceramic mug on a wooden table.' \
  --seed 42 --output /outputs/controlnet_sd15_seg_coco25/sample.png
```

## COCO evaluation

The evaluator downloads [25 COCO val2014 photos](../../../../evaluation/coco_control/samples.json), prepares the control maps and generates one image per caption.
It uses UperNet to label each source and output, then averages the class intersection over union (mIoU) per image.

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model controlnet_sd15_seg_coco25
```

The recorded means were **0.12342** on MLU590 and **0.11934** on A100.
See `outputs/controlnet_sd15_seg_coco25/coco-control-mlu590/result.json` for the mean and per-image scores.
