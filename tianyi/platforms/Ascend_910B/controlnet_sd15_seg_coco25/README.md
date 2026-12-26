# ControlNet 1.1 SD 1.5 Segmentation on Ascend 910B

Save the segmentation condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_seg/tree/210682041b41097834006a910b8773f423343900) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_seg_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_seg_coco25
```

| Single device | Mean IoU |
| --- | ---: |
| A100 | 0.119340811 |
| Ascend 910B2C | 0.11985108297566993 |
