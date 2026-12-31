# Lambda Image Variations (PNDM) on Ascend 910B

Save an image as `outputs/input.jpg`. The first run downloads the [weights](https://huggingface.co/lambda/sd-image-variations-diffusers).

```bash
bash tianyi/platforms/Ascend_910B/sd_image_variations/run.sh --image /outputs/input.jpg --output /outputs/variation.png
```

Mean paired CLIP cosine on 100 [ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2) images was 0.734699 on 910B and 0.734059 on A100.

```bash
python3 -m evaluation.imagenetv2_image_variations.evaluate_ascend910b
```
