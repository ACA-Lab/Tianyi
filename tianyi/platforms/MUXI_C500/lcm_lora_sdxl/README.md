# LCM-LoRA for SDXL on MetaX C500

LCM-LoRA edits a source image with a short SDXL sampling schedule. The launcher fuses the published LoRA into SDXL Base 1.0 in FP16 and resizes the input to 1024 × 1024. It requests four steps with strength 0.6 and guidance 1.0. [LoRA weights](https://huggingface.co/latent-consistency/lcm-lora-sdxl/tree/a18548dd4956b174ec5b0d78d340c8dae0a129cd) · [SDXL base weights](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md). Put `input.jpg` in your input directory.

```sh
export MUXI_RENDER_DEVICE=/dev/dri/renderD128  # Use your card's render node.
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/lcm_lora_sdxl/run.sh \
  --image /assets/input.jpg --prompt "Turn this into a pencil sketch" \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model lcm_lora_sdxl
```

The [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) evaluates 50 edits against their source images and instructions. The accepted C500 score was **0.552**.
