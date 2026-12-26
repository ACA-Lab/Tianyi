# SD VAE FT-MSE on Ascend 910B

The VAE uses the same [weights](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) as A100 and decodes the posterior mode in FP32 with HF32 disabled.

## Inference

Place an RGB image at `outputs/input.png` and run from the repository root.

```sh
bash tianyi/platforms/Ascend_910B/sd_vae_ft_mse/run.sh \
  --image /outputs/input.png --output /outputs/reconstructed.png
```

## Evaluation

The [DIV2K evaluator](../../../../evaluation/div2k_vae/README.md) downloads the [validation set](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) and reconstructs a 512 × 512 center crop from each of the 100 images.

```sh
python3 evaluation/div2k_vae/evaluate_ascend910b.py --model sd_vae_ft_mse
```

| Single device | RGB PSNR (dB) | Paired KID |
| --- | ---: | ---: |
| A100 | 26.3539027295 | 0.000103868492692 |
| Ascend 910B2C | 26.3541593262 | 0.000103974315282 |
