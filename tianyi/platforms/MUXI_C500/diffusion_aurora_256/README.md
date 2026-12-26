# Diffusion Aurora 256 on MetaX C500

Diffusion Aurora 256 generates 256 × 256 aurora images without a prompt. Both platforms use the same published FP32 U-Net and DDPM scheduler, with 1,000 steps and one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/li-yan/diffusion-aurora-256/tree/a3e389abdf5bc4ca395a92e517454fb55e1e7d0b)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/diffusion_aurora_256/run.sh --seed 42 --count 1 --output-dir /outputs/aurora
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) uses seeds 42 through 141 and 110 fixed Wikimedia Commons photos. The photos are center-cropped to 256 × 256. Both platforms score on the CPU with batches of 8. The archived FID was 154.6677 on C500 and 160.0848 on A100. [Reference photos and credits](../../../../evaluation/clean_fid/aurora_photos.csv)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model diffusion_aurora_256
```
