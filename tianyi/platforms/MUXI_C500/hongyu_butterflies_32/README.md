# Hongyu SD Class Butterflies 32 on MetaX C500

This unconditional DDPM generates 32 × 32 RGB butterfly images. Both platforms use the published FP32 U-Net and DDPM scheduler, with 1,000 steps and one image per seeded accelerator generator. [Published checkpoint](https://huggingface.co/Hongyu12123/sd-class-butterflies-32/tree/5f1444f62ca8e25a79cade85232a84c957f36b75)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/hongyu_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/hongyu-butterflies
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) compares images generated with seeds 42 through 141 with the 70 Imageomics test specimens, resized to 32 × 32 with RGB bicubic interpolation. Both platforms score on the CPU with batches of 8 and KID seed 0. The archived FID was 340.5483 on C500 and 340.5317 on A100. [Imageomics dataset](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill/tree/1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c)

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500 --model hongyu_butterflies_32
```
