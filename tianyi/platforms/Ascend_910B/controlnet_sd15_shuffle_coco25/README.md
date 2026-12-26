# ControlNet 1.1 SD 1.5 Shuffle on Ascend 910B

Save a shuffle condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11e_sd15_shuffle/tree/8cf275970f984acf5cc0fdfa537db8be098936a3) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_shuffle_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_shuffle_coco25
```

| Single device | RGB histogram similarity |
| --- | ---: |
| A100 | 0.9518238095 |
| Ascend 910B2C | 0.9523307412688544 |
