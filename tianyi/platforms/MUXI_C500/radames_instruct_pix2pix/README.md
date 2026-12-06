# Radames InstructPix2Pix on MetaX C500

InstructPix2Pix edits a source image using a text instruction. The C500 launcher downloads the same FP16 checkpoint used on A100 and keeps the input resolution for inference. [Model weights](https://huggingface.co/radames/instruct-pix2pix-img2img/tree/d984c358e5297da5385b7b807d2af7bf7f86aed4)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/radames_instruct_pix2pix/run.sh \
  --image /assets/input.jpg --prompt "Make it look like a pencil drawing" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model radames_instruct_pix2pix
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) applies one instruction per image and scores 50 edits. The accepted C500 score was **0.510**.
