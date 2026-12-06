# SD-Turbo image-to-image on MetaX C500

SD-Turbo edits a source image using a text instruction. The C500 launcher downloads the FP16 checkpoint used on A100 and resizes the source to 512 × 512. It uses the Euler scheduler with two steps and strength 0.5. [Model weights](https://huggingface.co/stabilityai/sd-turbo/tree/b261bac6fd2cf515557d5d0707481eafa0485ec2)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/sd_turbo_img2img/run.sh \
  --image /assets/input.jpg --prompt "Make it look like a watercolor painting" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model sd_turbo_img2img
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) compares 50 edits against their source images and instructions. This launcher scored **0.530** on C500. The archived C500 score was **0.538**.
