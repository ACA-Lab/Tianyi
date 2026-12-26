# lllyasviel/control_v11p_sd15_softedge on Ascend 910B

Save the hed condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_softedge/tree/b5bcad0c48e9b12f091968cf5eadbb89402d6bc9) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_softedge_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_softedge_coco25
```

| Single device | Edge F1 |
| --- | ---: |
| A100 | 0.8586420434 |
| Ascend 910B2C | 0.8588190980075587 |
