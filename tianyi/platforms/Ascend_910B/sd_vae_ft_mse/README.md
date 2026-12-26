# Stable Diffusion VAE FT-MSE on Ascend 910B

The VAE reconstructs RGB images in FP32 using the posterior mode, without latent scaling. The 910B adapter disables HF32 for convolution and matrix multiplication. It shares the [checkpoint configuration](../../../models/sd_vae_ft_mse/config.json) and [reconstruction code](../../../models/vae_reconstruction.py) with A100.

## Inference

Run from the repository root on an x86-64 host with Docker, the Ascend driver and CANN 9.1.0 under `/usr/local/Ascend`. Build the shared image once and place an input image at `outputs/input.png`.

```sh
docker build -t tianyi:ascend910b dockerfiles/ascend910b
export NPU_ID=0
mkdir -p outputs
bash tianyi/platforms/Ascend_910B/sd_vae_ft_mse/run.sh \
  --image /outputs/input.png --output /outputs/reconstructed.png
```

Diffusers downloads the [pinned safetensors checkpoint](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) on first use. Set `HF_HOME` and `TORCH_HOME` on the host to move the caches.

## Evaluation

```sh
python3 evaluation/div2k_vae/evaluate_ascend910b.py --model sd_vae_ft_mse
```

The evaluator downloads the [DIV2K validation archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) from ETH Zürich and the Inception weights from Clean-FID. DIV2K (NTIRE 2017) provides high-resolution photographs with fine detail for checking reconstruction loss. The [A100 protocol](../../../../evaluation/div2k_vae/README.md) uses the center 512 × 512 pixels of all 100 validation images.

Mean RGB PSNR measures pixel fidelity. Paired KID compares Inception features across the two image sets. Clean-FID 0.1.35 extracts features on CPU in batches of eight. Results and image pairs go to `outputs/sd_vae_ft_mse/div2k-ascend910b/`.

| Single device | PSNR (dB) | Paired KID |
| --- | ---: | ---: |
| A100 | 26.3539027295 | 0.000103868492692 |
| Ascend 910B2C (M001907, w8) | 26.3541593262 | 0.000103974315282 |
