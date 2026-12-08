# Qwen-Image-Edit-2511 SDNQ on MetaX C500

This model edits an image from a text instruction. It uses UINT4 rank-128
weights and INT8 matrix multiplication with 20 Euler steps and guidance 2.5.
The runner downloads the published weights from Hugging Face.
[Model weights](https://huggingface.co/kanttouchthis/Qwen-Image-Edit-2511-ComfyUI-SDNQ/tree/82dd404592f0461cd708e53c0b1b045a71c88d1e)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md)
and put `source.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/qwen_image_edit_2511_sdnq/run.sh \
  --image /assets/source.jpg --prompt "Render this scene in claymation style" \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_image_edit_2511_sdnq
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) scores 50
edits against their source images and instructions. With the same Judge
configuration, the archived C500 outputs scored **0.730** and the A100
outputs scored **0.740**.
