# Stable Diffusion 1.5 Inpainting on MLU590

This model fills a masked region from a text prompt. The ImgEdit task
uses a white mask covering the entire photo. The pipeline receives the
original RGB image and resizes it and the mask for 512 × 512 inference.

## Inference

The first run downloads the [FP16 weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb).
The [A100 configuration](../../../models/sd15_inpainting/config.json)
uses DDIM with 50 steps, guidance 7.5 and strength 1.0.

Example input · [castle.jpg](../../../models/sd15_inpainting/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/sd15_inpainting/run.sh \
  --image /workspace/tianyi/models/sd15_inpainting/castle.jpg \
  --prompt 'A watercolor painting of a castle on a hill.' \
  --seed 42 --output /outputs/sd15_inpainting/village.png
```

The CPU approximates two CUDA Philox draws for the initial noise and the
masked image latents. The VAE and UNet run on the MLU.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model sd15_inpainting
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored all 50
images. The mean was **2.26/5 (0.452)** on MLU590 and **2.37/5 (0.474)**
on A100.
