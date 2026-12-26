# EcomXL ControlNet Inpaint on MLU590

EcomXL redraws the background and composites the original foreground back
into the result. RMBG-2.0 predicts the foreground mask on the CPU. The
ControlNet and SDXL base run in FP16 on MLU with 25 DDPM steps, guidance 7,
and conditioning scale 0.5 at 1024 × 1024.
[ControlNet](https://huggingface.co/alimama-creative/EcomXL_controlnet_inpaint/tree/de990c34dbb2da48fbdb16b649793fb0db88f115) · [SDXL base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0/files?Revision=3bc892782d6062ef9e880390ee8b2d5d69273f38) · [Mask predictor](https://huggingface.co/1038lab/RMBG-2.0/tree/1cd4787601caeb4c8e826dba7ea8e2163b5208df)

Example input · [castle.jpg](../../../models/ecomxl_controlnet_inpaint/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/ecomxl_controlnet_inpaint/run.sh \
  --image /workspace/tianyi/models/ecomxl_controlnet_inpaint/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/garden.png
```

The evaluator downloads 50 ImgEdit inputs and scores the composites with the
same rubric and image processor as A100. The paired run used the same masks
on both devices.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model ecomxl_controlnet_inpaint
```
