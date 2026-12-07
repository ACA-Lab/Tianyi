# SD Class Butterflies 32 on MetaX C500

This DDPM generates 32 × 32 RGB butterfly images with the author's FP32 checkpoint and 1,000 DDPM steps. The evaluation generates all 100 images in one batch, using one accelerator generator per seed and a global seed of 42. [Published checkpoint](https://huggingface.co/ubermenchh/sd-class-butterflies-32/tree/49bab4096b5385554b1534c2b95fd520c4475f8f)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sd_class_butterflies_32/run.sh --seed 42 --count 100 --output-dir /outputs/butterflies
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) resizes the 70 public Imageomics test PNGs to 32 × 32 with RGB Lanczos interpolation. Both platforms score on the CPU with batches of 32 and KID seed 42. The archived FID was 324.9760 on C500 and 324.7670 on A100.

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model sd_class_butterflies_32
```
