# lllyasviel/sd-controlnet-openpose on Ascend 910B

Save the pose condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/sd-controlnet-openpose/tree/df796456519d1ac5dbe674caa0653fcc9673bca8) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/sd_controlnet_openpose_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model sd_controlnet_openpose_coco25
```

| Single device | CLIP retrieval accuracy |
| --- | ---: |
| A100 | 0.92 |
| Ascend 910B2C | 0.92 |
