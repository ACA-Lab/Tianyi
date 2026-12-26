# SD VAE FT-EMA on Ascend 910B

The VAE loads the [A100 checkpoint](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a) and decodes the posterior mode in FP32 with HF32 disabled.

## Inference

Save an RGB image as `outputs/input.png` and run from the repository root.

```sh
bash tianyi/platforms/Ascend_910B/sd_vae_ft_ema/run.sh \
  --image /outputs/input.png --output /outputs/reconstructed.png
```

## Evaluation

The [evaluator](../../../../evaluation/commons_vae_reconstruction/README.md) downloads the 96 [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/sources.jsonl) and measures RGB PSNR over each full 512 × 512 crop.

```sh
python3 evaluation/commons_vae_reconstruction/evaluate_ascend910b.py --model sd_vae_ft_ema
```

| Single device | RGB PSNR (dB) |
| --- | ---: |
| A100 | 29.3703863107708 |
| Ascend 910B2C | 29.37040340201214 |
