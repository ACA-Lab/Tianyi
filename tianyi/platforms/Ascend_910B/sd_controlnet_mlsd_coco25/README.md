# lllyasviel/sd-controlnet-mlsd on Ascend 910B

Save the mlsd condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-mlsd/tree/456fc1af4dc8f7d5fa6c949c5040d3828a24e3ad) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_mlsd_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_mlsd_coco25
```

| Single device | Line F1 |
| --- | ---: |
| A100 | 0.4184342436 |
| Ascend 910B2C | 0.424016285921341 |
