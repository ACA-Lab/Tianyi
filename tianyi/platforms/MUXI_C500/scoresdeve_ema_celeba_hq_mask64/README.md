# Score SDE VE EMA CelebA-HQ Mask 64 on MetaX C500

This unconditional model generates 64 × 64 RGB portraits. Both platforms load the author's FP32 U-Net, pipeline and variance-exploding scheduler. Inference uses 1,000 steps and one seeded CPU generator per image. [Author code and checkpoint](https://huggingface.co/eurecom-ds/scoresdeve-ema-celeba-hq-mask-64/tree/85395d01c998de31f3e18041dba5c7c4a8bb441e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/scoresdeve_ema_celeba_hq_mask64/run.sh --seed 42 --output-dir /outputs/celeba_hq_mask64
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 outputs with 500 test photographs from the CelebA-HQ Mask image field. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 98.2802 on C500 and 98.2916 on A100. [Public test data](https://huggingface.co/datasets/eurecom-ds/celeba_hq_mask/tree/f0eca23d9462ad3549451f559805d13d15a679cd)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model scoresdeve_ema_celeba_hq_mask64
```
