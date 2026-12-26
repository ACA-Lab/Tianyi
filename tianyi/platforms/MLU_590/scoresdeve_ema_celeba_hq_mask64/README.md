# Score SDE VE CelebA-HQ Mask 64 on MLU590

This EMA Score SDE VE checkpoint generates 64×64 samples in the CelebA-HQ mask domain. A100 and MLU590 load the same published pipeline, scheduler and UNet. A seeded CPU generator provides the noise for 1,000 sampling steps. [Checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-hq-mask-64/tree/85395d01c998de31f3e18041dba5c7c4a8bb441e)

```bash
bash tianyi/platforms/MLU_590/scoresdeve_ema_celeba_hq_mask64/run.sh --seed 42 --count 1 --output-dir /outputs/scoresdeve_ema_celeba_hq_mask64
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model scoresdeve_ema_celeba_hq_mask64
```

Clean-FID and KID compare 100 samples with the first 500 test images from the [CelebA-HQ Mask dataset](https://huggingface.co/datasets/eurecom-ds/celeba_hq_mask/tree/f0eca23d9462ad3549451f559805d13d15a679cd). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)
