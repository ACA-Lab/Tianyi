# SD ControlNet Canny on Ascend 910B

Save a canny condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-canny/tree/7f2f69197050967007f6bbd23ab5e52f0384162a) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_canny_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_canny_coco25
```

| Single device | Canny F1 |
| --- | ---: |
| A100 | 0.72784210 |
| Ascend 910B2C | 0.7268701048520687 |
