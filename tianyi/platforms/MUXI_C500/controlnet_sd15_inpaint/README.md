# ControlNet 1.1 Inpaint on MetaX C500

[ControlNet Inpaint](https://huggingface.co/lllyasviel/control_v11p_sd15_inpaint)
guides Stable Diffusion 1.5 to repaint masked pixels from a text instruction.
This example uses a white mask over the entire image, so every pixel can change.
It shares the [A100 pipeline](../../../models/controlnet_sd15_inpaint/README.md)
and loads the same FP16 weights. Both platforms resize the input to 512 × 512
and use 20 DDIM steps, guidance 7.5, control scale 0.5, strength 1 and eta 1.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) to build the shared
image and select a card. Put `input.jpg` in the input directory and run this
command from the repository root.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/controlnet_sd15_inpaint/run.sh \
  --image /assets/input.jpg --prompt "Turn the scene into a clay model" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) on the
50 fixed image and instruction pairs.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model controlnet_sd15_inpaint
```
