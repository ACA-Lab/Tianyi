# lllyasviel/control_v11p_sd15_mlsd on Ascend 910B

Save the mlsd condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_mlsd/tree/f6d481b1e7346b5067de10288329e64cb4d39537) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_mlsd_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_mlsd_coco25
```

| Single device | Line F1 |
| --- | ---: |
| A100 | 0.4429708594 |
| Ascend 910B2C | 0.4445912567967543 |
