# Pixel-Art JRPG Background Generator

Generate 128 × 128 pixel-art backgrounds on one A100 with the author's unconditional diffusion model and 256 DDIM denoising steps. [Model](https://huggingface.co/ayhant/Pixel-Art-JRPG-Background-Generator)

```sh
GPU_ID=0 bash tianyi/models/pixel_art_jrpg_background/run.sh --seed 42 --output-dir /outputs/pixel_art_jrpg_background
```

The archived evaluation compared 100 generated images with 20 hand-selected backgrounds. Reference images are downloaded from Pixilart and resized to 128 × 128 with Pillow bicubic interpolation. The exploratory FID was **324.14646676035716** and KID was **0.19912693738435444**. [Source dataset](https://huggingface.co/datasets/bghira/free-to-use-pixelart/tree/53caca03739b797f0a9924a7879babe98dc943bd)

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model pixel_art_jrpg_background
```
