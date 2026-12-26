# herooooooooo SD Class Butterflies 32 on MetaX C500

This unconditional DDPM generates 32 × 32 RGB butterfly images. Both platforms load the author's FP32 U-Net and run the published DDPM scheduler for 1,000 steps, generating one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/herooooooooo/sd-class-butterflies-32/tree/01cb4c61b8f0a8cb9e93fc0f751fd4650cf54144)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/herooooooooo_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/butterflies
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) uses seeds 42 through 141 and 70 Imageomics test specimens resized to 32 × 32 with RGB bicubic interpolation. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 273.4600 on C500 and 273.3106 on A100. [Imageomics dataset](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill/tree/1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c)

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model herooooooooo_butterflies_32
```
