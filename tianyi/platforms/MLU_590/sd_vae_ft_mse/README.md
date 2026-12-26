# Stable Diffusion VAE FT-MSE on MLU590

Stability AI's MSE-finetuned autoencoder reconstructs an RGB image from the posterior mode. The MLU590 port uses the same FP32 encode and decode steps as A100, with no latent scaling. [Weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)

## Inference

With the shared MLU590 image, place the input image in the output mount and run from the repository root. The launcher downloads the pinned VAE from Hugging Face.

Example input · [castle.jpg](../../../models/sd_vae_ft_mse/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/sd_vae_ft_mse/run.sh \
  --image /workspace/tianyi/models/sd_vae_ft_mse/castle.jpg \
  --output /outputs/reconstructed.png
```

## Evaluation

The evaluator downloads DIV2K from ETH Zürich and reconstructs 100 centered 512 × 512 validation crops. The corrected MLU590 run measured **26.35449 dB** mean RGB PSNR. The evaluator also reports paired polynomial KID. [Evaluation protocol](../../../../evaluation/div2k_vae/README.md)

```sh
python3 evaluation/div2k_vae/evaluate_MLU590.py --model sd_vae_ft_mse
```
