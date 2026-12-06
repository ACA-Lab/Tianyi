# Dreamer SDXL ControlNet Inpaint on MetaX C500

Dreamer uses a ControlNet and the SDXL base to generate an edit from a source image and a text prompt. The launcher downloads the FP16 ControlNet v2 and the same FP16 SDXL base used on A100. It passes the original RGB image to ControlNet and generates a 768 × 1280 output. [ControlNet weights](https://huggingface.co/destitech/controlnet-inpaint-dreamer-sdxl/tree/e37388101f7f551a0ed5a621c0d7da434f0e0124) · [SDXL base weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/dreamer_sdxl_controlnet_inpaint/run.sh \
  --image /assets/input.jpg --prompt "Make the scene look like a watercolor" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model dreamer_sdxl_controlnet_inpaint
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates 50 edits against their source images and instructions. The accepted C500 score was **0.518**.
