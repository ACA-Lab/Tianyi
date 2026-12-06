# Qwen Image Edit 2509 on MetaX C500

Qwen Image Edit 2509 edits a reference image from a text instruction. This launcher uses the original BF16 checkpoint with sequential CPU offload and generates each edit in 40 steps. It downloads the pinned weights from Hugging Face. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_image_edit_2509/run.sh \
  --image /assets/input.jpg --prompt "Turn the scene into a watercolor painting" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model qwen_image_edit_2509
```

The accepted C500 run scored **0.766** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
