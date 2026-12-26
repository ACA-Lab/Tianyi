# lllyasviel/sd-controlnet-normal on Ascend 910B

Save the dpt normals condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-normal/tree/1cbed9b3ca84422e4a2f23c14b9f5a114742b31d) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_normal_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_normal_coco25
```

| Single device | Mean cosine similarity |
| --- | ---: |
| A100 | 0.8078695428 |
| Ascend 910B2C | 0.8079207265377044 |
