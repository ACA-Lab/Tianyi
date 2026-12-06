# Qwen Edit 2509 Book Flatten and Crop on MetaX C500

This adapter flattens photographed book pages, reduces the center crease and crops the result. It uses the BF16 Qwen Image Edit 2509 base with the book adapter and a four-step Lightning adapter. On C500 it uses one card with sequential CPU offload. The launcher downloads the pinned Hugging Face weights. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Book adapter](https://huggingface.co/tarn59/book_flatten_and_crop_qwen_image_edit_2509/tree/535ab6cf275c41b544253757e9a7e404615eb024)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `book.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_edit_book_flatten/run.sh \
  --image /assets/book.jpg --prompt "Keep the printed text legible" \
  --seed 42 --output /outputs/flattened.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_edit_book_flatten
```

The accepted C500 run scored **0.782** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
