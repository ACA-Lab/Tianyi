# Google DDPM Church on MetaX C500

This unconditional DDPM generates 256 × 256 images of church exteriors. C500 and A100 use the same published FP32 U-Net and DDPM scheduler, with 1,000 steps and one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/google/ddpm-church-256/tree/5a1118b5a35e744d59a4215a8c72a4d7619b9e04)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_church/run.sh --seed 42 --count 1 --output-dir /outputs/church
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images, from seeds 42 through 141, with the 300 images in the LSUN church outdoor validation split. Both platforms score on the CPU with batches of 16 and KID seed 0. CPU rescoring of the archived images gave FID 79.4233 for C500 and 80.1145 for A100. [LSUN validation archive](https://huggingface.co/datasets/RichardErkhov/LSUN/tree/1ee52c98c617f4222220fb124d761bef00ae5fbc/scenes)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_church
```
