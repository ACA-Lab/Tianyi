# Benjamin Paine SD 1.5 Inpainting on MetaX C500

This Stable Diffusion 1.5 checkpoint fills a masked region from a text prompt.
ImgEdit provides no mask, so the pipeline covers the entire 512 × 512 image
with a white mask. The FP16 model uses 25 DDIM steps, guidance 7.5 and
strength 1.0.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads the [weights](https://modelscope.cn/models/benjamin-paine/stable-diffusion-v1-5-inpainting/files?Revision=b172781ee74ec5d779712cc00cd9bd620b318610)
from ModelScope on the first run. Use the [A100 settings](../../../models/benjamin_paine_sd15_inpainting/config.json)
with a source image and an editing prompt.

Example input · [castle.jpg](../../../models/benjamin_paine_sd15_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/benjamin_paine_sd15_inpainting/run.sh \
  --image /workspace/tianyi/models/benjamin_paine_sd15_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/benjamin_paine_sd15_inpainting/edited.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on
the same 50 images and instructions as A100, with seeds 42–91. ImgEdit
Judge scores each edit on three dimensions and reports the normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model benjamin_paine_sd15_inpainting
```
