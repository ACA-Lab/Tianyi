# ControlNet 1.1 SD 1.5 Canny on Ascend 910B

Save a canny condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_canny/tree/115a470d547982438f70198e353a921996e2e819) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_v11p_sd15_canny/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_v11p_sd15_canny
```

| Single device | Canny F1 |
| --- | ---: |
| A100 | 0.7310567554 |
| Ascend 910B2C | 0.7315006975111186 |
