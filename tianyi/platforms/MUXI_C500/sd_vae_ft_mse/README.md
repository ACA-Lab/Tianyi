# Stable Diffusion FT-MSE VAE on MetaX C500

Stability AI's FT-MSE autoencoder reconstructs a source image from its
latent representation. The C500 launcher uses the same
[VAE weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)
as A100 and decodes the posterior mode in FP32.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the repository root.

Example input · [castle.jpg](../../../models/sd_vae_ft_mse/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd_vae_ft_mse/run.sh \
  --image /workspace/tianyi/models/sd_vae_ft_mse/castle.jpg \
  --output /outputs/sd_vae_ft_mse/reconstruction.png
```

The [DIV2K evaluator](../../../../evaluation/div2k_vae/README.md) downloads
the 100 official validation images, reconstructs their 512 × 512 center crops
and reports RGB PSNR and paired KID. The archived mean PSNR was 26.354485 dB
on C500 and 26.353903 dB on A100.

```sh
python3 -m evaluation.div2k_vae.evaluate_MUXIC500 --model sd_vae_ft_mse
```
