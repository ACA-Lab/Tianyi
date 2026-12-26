# Pixel-Art JRPG Background Generator on MetaX C500

This unconditional diffusion model generates 128 × 128 pixel-art backgrounds. The C500 and A100 runners load the same FP32 model with its DDIM scheduler, run 256 denoising steps and use the same CUDA seeds. [Model](https://huggingface.co/ayhant/Pixel-Art-JRPG-Background-Generator/tree/5e3c0b872db2145de28162e3f3b53024b3892c0f)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/pixel_art_jrpg_background/run.sh \
  --seed 42 --output-dir /outputs/pixel_art_jrpg_background
```

The exploratory evaluation compares 100 generated images with 20 curated backgrounds resized to 128 × 128 with bicubic interpolation. Scoring both archived output sets with the C500 evaluator gave FID **327.84499** for C500 and **324.25941** for A100. [Reference set](https://huggingface.co/datasets/bghira/free-to-use-pixelart/tree/53caca03739b797f0a9924a7879babe98dc943bd) · [Evaluation protocol](../../../../evaluation/clean_fid/README.md)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model pixel_art_jrpg_background
```
