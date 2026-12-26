# SD ControlNet Depth on Ascend 910B

Save the depth condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-depth/tree/35e42a3ea49845b3c76f202f145f257b9fb1b7d4) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_depth_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_depth_coco25
```

| Single device | Spearman correlation |
| --- | ---: |
| A100 | 0.91896607 |
| Ascend 910B2C | 0.9170647760110644 |
