# Stable Diffusion VAE FT-MSE

Reconstruct an RGB image from the posterior mode of Stability AI's MSE-finetuned autoencoder. The A100 run used FP32 throughout and applied no scaling to the latent between encoding and decoding. [Weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/sd_vae_ft_mse/run.sh --image /workspace/tianyi/models/sd_vae_ft_mse/castle.jpg --output /outputs/reconstructed.png
python3 evaluation/div2k_vae/evaluate.py --model sd_vae_ft_mse
```

On 100 centered 512 × 512 DIV2K validation crops, the single-A100 run recorded mean RGB PSNR **26.3539027295 dB** and supplementary paired polynomial KID **0.000103868492692**. [Evaluation](../../../evaluation/div2k_vae/README.md)
