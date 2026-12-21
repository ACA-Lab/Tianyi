# Waifu Diffusion JiT on MetaX C500

Waifu Diffusion JiT generates 80 × 80 anime faces without a text prompt.
It runs 50 Euler steps and converts the final image from Lab to RGB.

## Inference

The [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) includes
the model and sampler from the [author's notebook](https://github.com/ruwwww/waifu_diffusion/blob/8c7f8435091b08fe87f6a7609ea3960dc50fe8f0/notebook.ipynb).
Set `MUXI_RENDER_DEVICE` and run the launcher to download the
[checkpoint](https://huggingface.co/ruwwww/waifu_diffusion) and save a PNG.

```sh
bash tianyi/platforms/MUXI_C500/ruwwww_waifu_diffusion/run.sh \
  --seed 42 --output-dir /outputs/ruwwww_waifu_diffusion
```

## Evaluation

The [AniGAN evaluation](../../../../evaluation/anigan_test/README.md)
generates 100 faces with seeds 42–141 and scores FID and KID against the
same 100 testA images as A100.

```sh
python3 -m evaluation.anigan_test.evaluate_MUXIC500 --model ruwwww_waifu_diffusion
```
