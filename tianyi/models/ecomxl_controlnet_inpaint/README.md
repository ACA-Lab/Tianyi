# EcomXL ControlNet Inpaint

EcomXL redraws the background and restores the original foreground in the final composite. The CPU stage prepares the original RMBG-2.0 binary selection, with a digest check on each frozen benchmark mask. The runner resizes the RGB source to 1024 × 1024 with Lanczos and the mask with nearest-neighbor interpolation, then sets the background to −1 in the ControlNet input. The Judge receives the composited image, the source and the original instruction. [Mask protocol and predictor](../kolors_inpainting/README.md)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/ecomxl_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/ecomxl_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model ecomxl_controlnet_inpaint
```

The original FP16 pipeline ran on one A100 using the SDXL 1.0 base, DDPM scheduling, 25 steps, guidance 7 and ControlNet conditioning scale 0.5. Each CUDA generator uses the seed of its source image. [ControlNet revision](https://huggingface.co/alimama-creative/EcomXL_controlnet_inpaint/tree/de990c34dbb2da48fbdb16b649793fb0db88f115) · [Base revision](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38)

Archived run `M000100-edit-15` scored 50 images. Its ImgEdit Judge mean was **2.33/5 (0.466)**. Eight responses violated the rubric’s ordering constraint and retained their recorded scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
