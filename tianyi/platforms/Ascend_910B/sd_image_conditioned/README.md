# Lambda Image Conditioned (PLMS) on Ascend 910B

Save an image as `outputs/input.jpg`. The first run downloads the [weights](https://huggingface.co/lambda/stable-diffusion-image-conditioned).

```bash
bash tianyi/platforms/Ascend_910B/sd_image_conditioned/run.sh --image /outputs/input.jpg --output /outputs/variation.png
```

Evaluate on 100 [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2) images.

```bash
python3 -m evaluation.imagenetv2_image_conditioned.evaluate_ascend910b
```
