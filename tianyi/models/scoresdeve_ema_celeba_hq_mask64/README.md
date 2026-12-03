# ScoreSDE VE EMA CelebA-HQ Mask 64

Sample unconditional 64 × 64 RGB images using the checkpoint’s own U-Net, variance-exploding scheduler and pipeline. The recorded run used FP32, 1,000 steps and a CPU random generator for each seed. [Author code and weights](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-hq-mask-64/tree/85395d01c998de31f3e18041dba5c7c4a8bb441e)

```sh
bash tianyi/models/scoresdeve_ema_celeba_hq_mask64/run.sh --seed 42 --output-dir /outputs/scoresdeve_ema_celeba_hq_mask64
python3 evaluation/clean_fid/evaluate.py --model scoresdeve_ema_celeba_hq_mask64
```

The A100 evaluation compared 100 generations with 500 test photographs from the CelebA-HQ Mask collection, using the image field. The CPU Clean-FID evaluation reported **98.2916026729176 FID** and 0.053521567136205796 KID. [Dataset and scoring](../../../evaluation/clean_fid/README.md)
