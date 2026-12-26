# SD VAE FT-EMA on MetaX C500

Stability AI's EMA-finetuned Stable Diffusion autoencoder reconstructs RGB images from the mode of the latent posterior. C500 uses the same FP32 checkpoint and reconstruction code as A100. [Model and weights](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [castle.jpg](../../../models/sd_vae_ft_ema/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/sd_vae_ft_ema/run.sh \
  --image /workspace/tianyi/models/sd_vae_ft_ema/castle.jpg \
  --output /outputs/restored.png
```

On 96 Wikimedia Commons portraits, mean RGB PSNR was **29.370459 dB** on C500 and **29.370386 dB** on A100. The evaluator also reports SSIM and paired KID. [Evaluation protocol](../../../../evaluation/commons_vae_reconstruction/README.md)

```sh
python3 -m evaluation.commons_vae_reconstruction.evaluate_MUXIC500
```
