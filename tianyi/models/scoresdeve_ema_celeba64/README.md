# ScoreSDE VE EMA CelebA 64

Sample unconditional 64 × 64 RGB images using the checkpoint’s own U-Net, variance-exploding scheduler and pipeline. The recorded run used FP32, 1,000 steps and a CPU random generator for each seed. [Author code and weights](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-64/tree/a3a1dc5571d1768963e14490a3f09b6fe0bb6335)

```sh
bash tianyi/models/scoresdeve_ema_celeba64/run.sh --seed 42 --output-dir /outputs/scoresdeve_ema_celeba64
python3 evaluation/celeba_kid/evaluate.py --model scoresdeve_ema_celeba64
```

On one A100, the original evaluation compared 100 generations with all 19,962 images in the processed CelebA test split. Clean-FID KID was **0.021341814137468426**, with a companion FID of 77.96905487251456. [Dataset and scoring](../../../evaluation/celeba_kid/README.md)
