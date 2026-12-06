# Qwen Edit 2511 Style Transfer on MetaX C500

This adapter applies the style of a reference image to a source image using Qwen Image Edit 2511. It preserves source and reference order and generates a 768 × 768 edit in 20 steps. The launcher downloads the pinned base model and adapter. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9) · [Style Transfer adapter](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Style-Transfer/tree/7e215b9ddfcff4903a5aa83c25417955ba73c5ec)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `source.png` and `reference.png` in your input directory and pass the source first.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_2511_style_transfer/run.sh \
  --image /assets/source.png /assets/reference.png \
  --prompt "style transfer, Change the style of Figure 1 to the style of Figure 2." \
  --seed 42 --output /outputs/styled.png
```

## Evaluation

```sh
python3 -m evaluation.pst50.evaluate_MUXIC500 --model qwen_2511_style_transfer
```

The [PST50 benchmark](../../../../evaluation/pst50/README.md) scores the 50 original source and style pairs. The accepted C500 score was **0.558**.
