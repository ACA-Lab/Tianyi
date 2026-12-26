# Score SDE VE CelebA 64 on MLU590

This EMA Score SDE VE model generates 64×64 CelebA faces. The A100 and MLU590 entry points load the author's pipeline and use a fresh seeded CPU noise generator for each 1,000-step sample. [Checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-64/tree/a3a1dc5571d1768963e14490a3f09b6fe0bb6335)

```bash
bash tianyi/platforms/MLU_590/scoresdeve_ema_celeba64/run.sh --seed 42 --count 1 --output-dir /outputs/scoresdeve_ema_celeba64
```

```bash
python3 evaluation/celeba_kid/evaluate_MLU590.py --model scoresdeve_ema_celeba64
```

The evaluation extracts Clean-FID features from 100 generated images and all 19,962 [processed CelebA test images](https://huggingface.co/datasets/eurecom-ds/processed_celeba/tree/b39a7051e70ee3f55d69952967b884acc647db39). KID is the primary metric. [Dataset and scoring](../../../../evaluation/celeba_kid/README.md)
