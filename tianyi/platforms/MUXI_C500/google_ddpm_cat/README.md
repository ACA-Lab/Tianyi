# Google DDPM Cat on MetaX C500

This unconditional DDPM generates 256 × 256 cat images. Both platforms use the same published FP32 U-Net, 1,000 DDPM steps and one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/google/ddpm-cat-256/tree/82ca0d5db4a5ec6ff0e9be8d86852490bc18a3d9)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_cat/run.sh --seed 42 --count 1 --output-dir /outputs/cat
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images from seeds 42 through 141 with 300 fixed iNaturalist cat photos. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 206.6385 on C500 and 216.5305 on A100. [Reference photos and credits](../../../../evaluation/clean_fid/inaturalist_cats.csv)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_cat
```
