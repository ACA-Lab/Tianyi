# EcomXL ControlNet Inpaint on MetaX C500

EcomXL changes a product's background while keeping the original foreground.
The launcher prepares a background mask on the CPU with
[RMBG-2.0](https://huggingface.co/1038lab/RMBG-2.0/tree/1cd4787601caeb4c8e826dba7ea8e2163b5208df).
The FP16 pipeline runs 25 DDPM steps at 1024 × 1024 with guidance 7 and
ControlNet scale 0.5. It then composites the original foreground over the
new background. The VAE decodes in FP32, as on A100.

## Inference

[Build the shared image](../README.md#setup) from the repository root and set
`MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher
downloads the [ControlNet](https://huggingface.co/alimama-creative/EcomXL_controlnet_inpaint/tree/de990c34dbb2da48fbdb16b649793fb0db88f115)
and [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)
used on A100. [BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) is
licensed under CC BY-NC 4.0.

Example input · [castle.jpg](../../../models/ecomxl_controlnet_inpaint/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ecomxl_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/ecomxl_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/ecomxl_controlnet_inpaint/edited.png
```

## Evaluation

Run the [ImgEdit benchmark](../../../../evaluation/imgedit/README.md) with
the same 50 source images, instructions and seeds as A100. The Judge
compares each composite with its source image and instruction.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model ecomxl_controlnet_inpaint
```
