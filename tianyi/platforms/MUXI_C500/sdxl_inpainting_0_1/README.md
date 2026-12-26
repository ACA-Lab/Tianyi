# SDXL 1.0 Inpainting on MetaX C500

SDXL Inpainting 0.1 uses a nine-channel U-Net to repaint masked pixels. The
runner resizes the input to 1024 × 1024 and uses a white mask over the full
frame. The FP16 pipeline runs 20 Euler steps with guidance 8 and strength
0.99.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads the [weights](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1/tree/115134f363124c53c7d878647567d04daf26e41e)
from Hugging Face on the first run. Use the [A100 settings](../../../models/sdxl_inpainting_0_1/config.json)
with a source image and an editing prompt.

Example input · [castle.jpg](../../../models/sdxl_inpainting_0_1/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_inpainting_0_1/run.sh \
  --image /workspace/tianyi/models/sdxl_inpainting_0_1/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/sdxl_inpainting_0_1/edited.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on
the same 50 images and instructions as A100, with seeds 42–91. ImgEdit
Judge scores each edit on three dimensions and reports the normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model sdxl_inpainting_0_1
```
