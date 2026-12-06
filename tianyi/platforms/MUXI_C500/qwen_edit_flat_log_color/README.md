# Qwen Edit 2509 Flat Log Color on MetaX C500

Flat Log Color uses a Qwen Image Edit 2509 adapter to create a low-contrast, desaturated image resembling a camera log profile. It adds the adapter's log-color prefix to the supplied instruction and renders a 512 × 512 image in 12 steps. The launcher downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Flat Log Color adapter](https://huggingface.co/tlennon-ie/QwenEdit2509-FlatLogColor/tree/82836e1fa60c19634981b6ff9463312ffe25530a)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_edit_flat_log_color/run.sh \
  --image /assets/input.jpg --prompt "Preserve details in the bright sky" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_flat_log_color
```

The accepted C500 run scored **0.606** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
