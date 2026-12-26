# ControlNet 1.1 SD 1.5 NormalBae on Ascend 910B

Save the surface normal condition image as `outputs/condition.png`. The [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae/tree/cb7296e6587a219068e9d65864e38729cd862aa8) runs with SD 1.5 at 512 × 512.

```sh
bash tianyi/platforms/Ascend_910B/controlnet_sd15_normalbae_coco25/run.sh \
  --image /outputs/condition.png --prompt "Two giraffes by a window" --output /outputs/result.png
```

The [COCO evaluator](../../../../evaluation/coco_control/README.md) downloads the 25 validation images and prepares the conditions from the original photos.

```sh
python3 -m evaluation.coco_control.evaluate_ascend910b --model controlnet_sd15_normalbae_coco25
```

| Single device | Mean cosine similarity |
| --- | ---: |
| A100 | 0.89566037 |
| Ascend 910B2C | 0.8956370162963867 |
