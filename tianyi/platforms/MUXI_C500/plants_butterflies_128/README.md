# Plants Butterfly DDPM on MetaX C500

This unconditional DDPM generates 128 × 128 butterfly images. Both platforms use the published FP32 U-Net and run 1,000 DDPM steps with one seeded accelerator generator per image. [Published checkpoint](https://huggingface.co/Plants/sd-class-butterflies-32/tree/5528ad3cb630b09e2a3087ea32e1cd34bf9539c6)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/plants_butterflies_128/run.sh --seed 42 --output-dir /outputs/butterflies
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) compares 100 generated images with 70 public Imageomics specimens resized to 128 × 128 using RGB bicubic interpolation. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 374.3674 on C500 and 391.1653 on A100.

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model plants_butterflies_128
```
