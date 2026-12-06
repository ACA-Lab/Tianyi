# Zoom Out Kontext LoRA on MetaX C500

Zoom Out extends the scene beyond the edges of a reference image. Both platforms use a 512 × 512 center crop, the BF16 FLUX.1 Kontext base, 20 denoising steps and guidance 3.5. The first run downloads the pinned [LoRA](https://huggingface.co/reverentelusarca/flux-kontext-zoom-out-lora/tree/e1129d8098e60a7b8be3b4bfb7186fdafe8bc4d6) and [FLUX.1 Kontext base](https://modelscope.cn/models/black-forest-labs/FLUX.1-Kontext-dev/tree/5c690de7673c75afa6fa81d0f5f198216f088d33).

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to your card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/zoom_out_kontext_lora/run.sh \
  --image /assets/input.jpg --prompt "Zoom out to show more of the coastline" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model zoom_out_kontext_lora
```

The accepted C500 run scored **0.662** on the same 50 samples as A100, which scored **0.666**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
