# Furception VAE on MLU590

Furception is an image autoencoder. It encodes an RGB image to the mode of its latent distribution and decodes that latent back to RGB in FP32 on MLU590. The first run downloads the Diffusers checkpoint from Hugging Face. [Weights](https://huggingface.co/RedRocket/furception_vae/tree/cccb6c61024f265667b2eb90b036d79c935d552e/diffusers_torch)

## Inference

Place an RGB image at `outputs/furception_vae/input.png` before running this command from the repository root. Both dimensions must be multiples of eight. With the default mount, the reconstruction is saved next to the input.

```sh
bash tianyi/platforms/MLU_590/furception_vae/run.sh \
  --image /outputs/furception_vae/input.png \
  --output /outputs/furception_vae/reconstruction.png
```

## Evaluation

The evaluator downloads the Set14 4× pairs, reconstructs the 14 aligned high-resolution center crops and averages RGB PSNR and SSIM. The archived MLU590 run measured **25.9235 dB PSNR** and **0.73876 SSIM**. [Set14 protocol](../../../../evaluation/set14_vae/README.md)

```sh
python3 evaluation/set14_vae/evaluate_MLU590.py --model furception_vae
```

Reconstructions, per-image scores and `metrics.json` are saved under `outputs/furception_vae/set14-mlu590/`.
