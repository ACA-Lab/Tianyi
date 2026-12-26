# lllyasviel/sd-controlnet-scribble on Ascend 910B

Save the scribble condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-scribble/tree/864edcd5ccc6ee2695eeebea5b4512100c83e7b3) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_scribble_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_scribble_coco25
```

| Single device | Scribble F1 |
| --- | ---: |
| A100 | 0.6574764511 |
| Ascend 910B2C | 0.6567553833274922 |
