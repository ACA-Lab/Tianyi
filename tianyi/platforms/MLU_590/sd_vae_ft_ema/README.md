# Stable Diffusion VAE FT-EMA on MLU590

Stability AI’s EMA-finetuned autoencoder reconstructs an RGB image by decoding the mode of the latent posterior. The shared MLU590 image downloads the [same FP32 checkpoint as A100](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a).

Example input · [castle.jpg](../../../models/sd_vae_ft_ema/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd_vae_ft_ema/run.sh \
  --image /workspace/tianyi/models/sd_vae_ft_ema/castle.jpg \
  --output /outputs/reconstructed.png
```

```sh
python3 evaluation/commons_vae_reconstruction/evaluate_MLU590.py --model sd_vae_ft_ema
```

The evaluator reconstructs the same 96 Wikimedia Commons portraits as A100 and reports RGB PSNR, SSIM and paired KID. See [the evaluation protocol](../../../../evaluation/commons_vae_reconstruction/README.md).
