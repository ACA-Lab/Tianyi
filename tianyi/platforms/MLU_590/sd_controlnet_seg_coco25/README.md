# SD ControlNet Segmentation on MLU590

[SD ControlNet Segmentation](https://huggingface.co/lllyasviel/sd-controlnet-seg) guides Stable Diffusion 1.5 with a color-coded map of the scene. The [A100 settings](../../../models/sd_controlnet_seg_coco25/config.json) use FP16, 20 UniPC steps and guidance 7.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the weights from Hugging Face and ModelScope.

For your own maps, use the [ADE20K palette](../../../../evaluation/coco_control/ade20k_palette.json).

Example input · [mug-regions.png](../../../models/sd_controlnet_seg_coco25/mug-regions.png)

```sh
bash tianyi/platforms/MLU_590/sd_controlnet_seg_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_seg_coco25/mug-regions.png \
  --prompt 'A ceramic mug on a wooden table.' \
  --seed 42 --output /outputs/street.png
```

## Evaluation

[COCO Control](../../../../evaluation/coco_control/README.md) uses 25 images from COCO 2014 validation. UperNet produces both the input map and the labels for each generated image. The score averages per-image mIoU at 512 × 512, measuring how closely generation follows the input map.

```sh
python3 evaluation/coco_control/evaluate_MLU590.py --model sd_controlnet_seg_coco25
```
