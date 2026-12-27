# Klein manga colorization on Ascend 910B

Put the grayscale page first and the color reference second. The runner downloads [Klein Base 9B](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B) and the [colorization LoRA](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA), then resizes both images to 512 × 512.

```bash
bash tianyi/platforms/Ascend_910B/klein_manga_colorization/run.sh --image /outputs/page.png /outputs/reference.jpg --prompt 'Colorize the page using the reference colors.' --output /outputs/color.png
```

Evaluate 50 [Pepper&Carrot pages](../../../../evaluation/peppercarrot_color/) by David Revoy.

```bash
python3 -m evaluation.peppercarrot_color.evaluate_ascend910b --model klein_manga_colorization
```
