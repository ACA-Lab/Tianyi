# Score SDE VE CelebA-HQ Mask on Ascend 910B

Generate one 64×64 image with the [Hugging Face checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-hq-mask-64/tree/85395d01c998de31f3e18041dba5c7c4a8bb441e) and 1,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/scoresdeve_ema_celeba_hq_mask64/run.sh --seed 42 --output-dir /outputs/scoresdeve_ema_celeba_hq_mask64
```

Score 100 images against 500 [CelebA-HQ Mask](https://huggingface.co/datasets/eurecom-ds/celeba_hq_mask) test images with Clean-FID and KID.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model scoresdeve_ema_celeba_hq_mask64
```
