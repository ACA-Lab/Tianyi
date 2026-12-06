# Qwen Image Edit MeiTu on MetaX C500

MeiTu edits an image from a text instruction using the FP8 Qwen Image Edit checkpoint and a four-step Lightning adapter. The original workflow fits the longer side to 1152 pixels and preserves the input aspect ratio before padding. The launcher downloads the pinned Hugging Face weights. [MeiTu checkpoint](https://huggingface.co/joyfox/Qwen-Image-Edit-MeiTu/tree/511dbfc6e1f1a9cab8fbb46c710b9d493bd7036c) · [Lightning adapter](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/joyfox_qwen_meitu/run.sh \
  --image /assets/input.jpg --prompt "Change the background to a cloudy sky" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model joyfox_qwen_meitu
```

The accepted C500 run scored **0.770** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
