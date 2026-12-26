# lllyasviel/sd-controlnet-hed on Ascend 910B

Save the hed condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-hed/tree/04473d9334ab44908daa66107bbfb6f710aa056d) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_hed_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_hed_coco25
```

| Single device | Edge F1 |
| --- | ---: |
| A100 | 0.780224457 |
| Ascend 910B2C | 0.7798822383808434 |
