# LTXV Spatial Upscaler 0.9.7 on MetaX C500

The LTXV upscaler doubles the spatial dimensions of a sequence of RGB frames using the [author's latent upsampler and VAE](https://huggingface.co/Lightricks/ltxv-spatial-upscaler-0.9.7/tree/c96c168c2bd8bbc82c9fe8259e5f89f8b2ea293f). It uses the same BF16 VAE settings and seeded posterior sampling as A100. Input dimensions must be divisible by 32. Supply 8k + 1 frames named in playback order.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [upscale-small](../../../models/ltxv_spatial_upscaler/upscale-small/)

```sh
bash tianyi/platforms/MUXI_C500/ltxv_spatial_upscaler/run.sh \
  --input-dir /workspace/tianyi/models/ltxv_spatial_upscaler/upscale-small \
  --output-dir /outputs/upscaled --seed 42
```

The [DAVIS evaluation](../../../../evaluation/davis_spatial_upscale/README.md) compares 495 restored frames with their high-resolution references using RGB SSIM and PSNR.

```sh
python3 -m evaluation.davis_spatial_upscale.evaluate_MUXIC500 --model ltxv_spatial_upscaler
```
