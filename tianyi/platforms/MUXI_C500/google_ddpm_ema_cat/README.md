# Google EMA DDPM Cat on MetaX C500

This unconditional DDPM generates 256 × 256 cat images using Google's EMA checkpoint. C500 and A100 use the same published FP32 weights, 1,000 steps with the published DDPM scheduler, and a seeded accelerator generator for each image. [Published checkpoint](https://huggingface.co/google/ddpm-ema-cat-256/tree/9517646c0efb301d44709f2e294f1548a6fdc408)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_ema_cat/run.sh --seed 42 --count 1 --output-dir /outputs/ema-cat
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 images generated with seeds 42 through 141 against 300 iNaturalist cat photos. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 209.5275 on C500 and 212.0692 on A100. [Reference photos and credits](../../../../evaluation/clean_fid/inaturalist_cats.csv)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_ema_cat
```
