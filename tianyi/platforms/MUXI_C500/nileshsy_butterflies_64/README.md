# Nileshsy Butterfly DDPM 64 on MetaX C500

This unconditional DDPM generates 64 × 64 butterfly images. It uses the author's FP32 U-Net, 1,000 DDPM steps and batches of four with independently seeded accelerator generators. [Published checkpoint](https://huggingface.co/nileshsy/sd-class-butterflies-64_new/tree/f7d0a4bb2c00005a850670240920911707422ebb)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/nileshsy_butterflies_64/run.sh --seed 42 --count 4 --output-dir /outputs/butterflies
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) compares 100 generated images with the 70 original Imageomics test PNGs. Both platforms score on the CPU with batches of 32 and KID seed 42. The archived FID was 205.0975 on C500 and 204.9904 on A100.

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model nileshsy_butterflies_64
```
