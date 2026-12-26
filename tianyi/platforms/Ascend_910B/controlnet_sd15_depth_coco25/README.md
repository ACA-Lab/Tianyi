# ControlNet 1.1 SD 1.5 Depth on Ascend 910B

Save the depth condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth/tree/539f99181d33db39cf1af2e517cd8056785f0a87) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_depth_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_depth_coco25
```

| Single device | Spearman correlation |
| --- | ---: |
| A100 | 0.92313572 |
| Ascend 910B2C | 0.9239871150820764 |
