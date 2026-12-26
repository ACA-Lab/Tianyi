# SD ControlNet Segmentation on Ascend 910B

Save the segmentation condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-seg/tree/ecdcb5645b5099c9a7500a504fb9ab3f743c4d96) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_seg_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_seg_coco25
```

| Single device | Mean IoU |
| --- | ---: |
| A100 | 0.100116136 |
| Ascend 910B2C | 0.10082130309235067 |
