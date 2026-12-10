# SD VAE FT-EMA

M001905 reconstructs RGB images with Stability AI’s EMA-finetuned Stable Diffusion autoencoder. It loads the Diffusers FP32 checkpoint and decodes the mode of the latent posterior. [Model and weights](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd_vae_ft_ema/run.sh --image /workspace/tianyi/models/sd_vae_ft_ema/castle.jpg --output /outputs/restored.png
python3 evaluation/commons_vae_reconstruction/evaluate.py --model sd_vae_ft_ema
```

One A100 reconstructed 96 Wikimedia Commons portraits at 512 × 512. Mean RGB PSNR was **29.370386 dB**, mean SSIM was 0.836350 and paired KID was 0.0000849290. [Evaluation](../../../evaluation/commons_vae_reconstruction)
