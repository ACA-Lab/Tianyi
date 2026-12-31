# Score SDE VE CelebA on Ascend 910B

Generate one 64×64 image with the [Hugging Face checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-64/tree/a3a1dc5571d1768963e14490a3f09b6fe0bb6335) and 1,000 FP32 sampling steps.

```bash
bash tianyi/platforms/Ascend_910B/scoresdeve_ema_celeba64/run.sh --seed 42 --output-dir /outputs/scoresdeve_ema_celeba64
```

Score 100 images against 19,962 [processed CelebA](https://huggingface.co/datasets/eurecom-ds/processed_celeba) test images with Clean-FID and KID.

```bash
python3 -m evaluation.celeba_kid.evaluate_ascend910b --model scoresdeve_ema_celeba64
```
