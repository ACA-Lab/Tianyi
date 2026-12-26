# DreamShaper 8 Inpainting on MetaX C500

DreamShaper 8 Inpainting fills masked regions from a text description. For
ImgEdit the mask covers the whole 512 × 512 image. The FP16 pipeline uses 25
DEIS steps, guidance 7.5 and strength 1.0.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads the [weights](https://huggingface.co/Lykon/dreamshaper-8-inpainting/tree/a09e9d0bb9849aaf46c8fc59dfa604796da15a39)
from Hugging Face on the first run. Use the [A100 settings](../../../models/dreamshaper_8_inpainting/config.json)
with a source image and an editing prompt.

Example input · [castle.jpg](../../../models/dreamshaper_8_inpainting/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/dreamshaper_8_inpainting/run.sh \
  --image /workspace/tianyi/models/dreamshaper_8_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/dreamshaper_8_inpainting/edited.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on
the same 50 images and instructions as A100, with seeds 42–91. ImgEdit
Judge scores each edit on three dimensions and reports the normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model dreamshaper_8_inpainting
```
