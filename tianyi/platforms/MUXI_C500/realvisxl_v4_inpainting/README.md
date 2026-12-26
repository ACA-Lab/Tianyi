# RealVisXL V4.0 Inpainting on MetaX C500

RealVisXL V4.0 is an SDXL inpainting model for photographic images. The runner
resizes each source to 768 × 768 and masks the full frame. The FP16 pipeline
requests 25 Euler steps, guidance 7.0, strength 0.9999 and the fixed A100 negative
prompt.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads the [weights](https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting/tree/d96a5d31bda33a1295cac59cae975b5ac4875339)
from Hugging Face on the first run. Use the [A100 settings](../../../models/realvisxl_v4_inpainting/config.json)
with a source image and an editing prompt.

Example input · [castle.jpg](../../../models/realvisxl_v4_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/realvisxl_v4_inpainting/run.sh \
  --image /workspace/tianyi/models/realvisxl_v4_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/realvisxl_v4_inpainting/edited.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on
the same 50 images and instructions as A100, with seeds 42–91. ImgEdit
Judge scores each edit on three dimensions and reports the normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model realvisxl_v4_inpainting
```
