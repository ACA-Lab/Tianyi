# Qwen Edit 2509 Photous on MetaX C500

Photous is a LoRA for instruction-guided photo editing with Qwen Image Edit 2509. It takes the source image at its original size and generates a 1024 × 1024 edit. The launcher downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Photous adapter](https://huggingface.co/joyfox/Qwen-Image-Edit-2509-photous/tree/7d0d3594e6ef74d1c4c65d26f9879dc85e081a87)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_edit_2509_photous/run.sh \
  --image /assets/input.jpg --prompt "Give the photo warm autumn colors" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_2509_photous
```

The accepted C500 run scored **0.776** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
