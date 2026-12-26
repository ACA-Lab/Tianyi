# lllyasviel/control_v11p_sd15_lineart on Ascend 910B

Save the lineart condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_lineart/tree/8a158f547e031c5b8fbca19ead09a74767ff4db0) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_lineart_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_lineart_coco25
```

| Single device | Line F1 |
| --- | ---: |
| A100 | 0.6335206126 |
| Ascend 910B2C | 0.633838652379065 |
