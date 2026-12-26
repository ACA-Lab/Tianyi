# lllyasviel/control_v11p_sd15_scribble on Ascend 910B

Save the scribble condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble/tree/3564ec7b87dd706d5fc760d21c9e90bb160d1e9f) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_scribble_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_scribble_coco25
```

| Single device | Scribble F1 |
| --- | ---: |
| A100 | 0.625420328 |
| Ascend 910B2C | 0.6253359422796947 |
