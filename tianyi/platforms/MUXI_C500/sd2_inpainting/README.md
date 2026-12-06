# Stable Diffusion 2 inpainting on MetaX C500

Stable Diffusion 2 fills a masked region using a text instruction. This launcher supplies a full-frame white mask and uses the FP16 Diffusers checkpoint shared with A100. The pipeline samples at 512 × 512 with the PNDM scheduler. [Model weights](https://huggingface.co/sd2-community/stable-diffusion-2-inpainting/tree/5f74973cbb64c8568780732c17f43eb269d63a0d)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/sd2_inpainting/run.sh \
  --image /assets/input.jpg --prompt "A hillside village in the snow" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sd2_inpainting
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates all 50 edited images against their sources and instructions. The accepted C500 outputs scored **0.452** with the original Judge.
