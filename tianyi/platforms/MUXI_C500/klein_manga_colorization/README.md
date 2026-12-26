# FLUX.2 Klein manga colorization on MetaX C500

This FLUX.2 Klein Base 9B adapter colorizes a grayscale comic page using a separate color reference. Both platforms resize the page and reference to 512 × 512, prepend the author's `mngclranm,` trigger, and use BF16 with 50 steps, guidance 4, and a seeded CPU generator. [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=332e29c86837a0143b3984ebda6f875fd9df76ab) · [Colorization adapter](https://huggingface.co/thedeoxen/FLUX.2-klein-9B-manga-colorization-by-reference-LORA/tree/f12718f072b6f3d0067c5bccedc5a479bf518685)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [avatar-line.png](../../../models/klein_manga_colorization/avatar-line.png) · [avatar.png](../../../models/klein_manga_colorization/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_manga_colorization/run.sh \
  --image /workspace/tianyi/models/klein_manga_colorization/avatar-line.png \
          /workspace/tianyi/models/klein_manga_colorization/avatar.png \
  --prompt 'Colorize the line drawing using the second image as a color reference.' \
  --seed 42 --output /outputs/colorized.png
```

## Evaluation

ImgEdit Judge scores 50 fixed Pepper&Carrot pages with the grayscale page, color reference and generated result in that order. The archived scores were **0.730** on C500 and **0.710** on A100. [Dataset and scoring](../../../../evaluation/peppercarrot_color/README.md)

```sh
python3 -m evaluation.peppercarrot_color.evaluate_MUXIC500 --model klein_manga_colorization
```
