# SDXL VAE FP16 Fix on Ascend 910B

The VAE loads the [A100 checkpoint](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/tree/207b116dae70ace3637169f1ddd2434b91b3a8cd) and decodes the posterior mode in FP32 with HF32 disabled.

## Inference

Save an RGB image as `outputs/input.png` and run from the repository root.

```sh
bash tianyi/platforms/Ascend_910B/sdxl_vae_fp16_fix/run.sh \
  --image /outputs/input.png --output /outputs/reconstructed.png
```

## Evaluation

The [DIV2K evaluator](../../../../evaluation/div2k_vae/README.md) downloads the [validation set](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) and reconstructs a 512 × 512 center crop from each of the 100 images. Clean-FID runs on CPU.

```sh
python3 evaluation/div2k_vae/evaluate_ascend910b.py --model sdxl_vae_fp16_fix
```

| Single device | FID |
| --- | ---: |
| A100 | 18.26243107444094 |
| Ascend 910B2C | 18.282408176853153 |
