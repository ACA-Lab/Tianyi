# Google DDPM Bedroom on MetaX C500

This unconditional DDPM generates 256 × 256 bedroom images. Both platforms load the author's FP32 checkpoint and run 1,000 steps with the published DDPM scheduler, one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/google/ddpm-bedroom-256/tree/d6ccd889ac8a4c072ae35e63fed664718cdaa060)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_bedroom/run.sh --seed 42 --count 1 --output-dir /outputs/bedroom
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images, from seeds 42 through 141, against the complete 300-image LSUN bedroom validation split. Both platforms score on the accelerator with batches of 32. The archived primary FID was 89.0259 on C500 and 89.3649 on A100. [LSUN validation archive](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_bedroom
```
