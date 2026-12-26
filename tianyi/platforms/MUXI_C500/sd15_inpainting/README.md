# Stable Diffusion 1.5 Inpainting on MetaX C500

Stable Diffusion 1.5 Inpainting redraws the masked part of an image from a
text prompt. ImgEdit supplies an image and an instruction, so the runner
applies a white mask over the full source image. It shares the [A100
configuration](../../../models/sd15_inpainting/config.json) and uses FP16,
512 × 512 output, 50 DDIM steps, guidance 7.5 and strength 1.0.

## Inference

Use the shared [C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the [checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb)
from Hugging Face.

Example input · [castle.jpg](../../../models/sd15_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd15_inpainting/run.sh \
  --image /workspace/tianyi/models/sd15_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/sd15_inpainting/edited.png
```

## Evaluation

The [ImgEdit evaluator](../../../../evaluation/imgedit/README.md) downloads
the [benchmark and Judge](https://huggingface.co/datasets/sysuyy/ImgEdit)
from Hugging Face. It runs the same 50 edits as A100 with seeds 42–91 and
reports the mean of the three scores per image, averaged over all 50 images
and normalized to a scale of 0 to 1.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sd15_inpainting
```
