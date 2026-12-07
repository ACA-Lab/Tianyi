# SD Aurora 128 on MetaX C500

SD Aurora is an unconditional DDPM that generates 128 × 128 aurora images. Both platforms load the published FP32 U-Net and run 1,000 DDPM steps with one seeded accelerator generator per image. [Published checkpoint](https://huggingface.co/alkiskoudounas/sd-aurora-128px/tree/c710dbfcf9a5d19d47dfef8eb1406a2e44f4ef61)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sd_aurora_128/run.sh --seed 42 --output-dir /outputs/sd_aurora_128
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) scores 100 images against 110 Wikimedia Commons photos cropped to 128 × 128. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 300.9937 on C500 and 303.2455 on A100. [Photographer credits](../../../../evaluation/clean_fid/aurora_photos.csv)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model sd_aurora_128
```
