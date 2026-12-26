# Ceyda Butterfly GAN on MetaX C500

This HugGAN LightweightGAN generates 512 × 512 RGB butterfly images. Both platforms use the same FP32 generator and draw a 256-element Gaussian latent on the accelerator for each seed. [Published checkpoint](https://huggingface.co/ceyda/butterfly_cropped_uniq1K_512/tree/3de0a5868dd44dc17e98375ecdc79ca4b83be95d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ceyda_butterfly_gan/run.sh --seed 42 --count 1 --output-dir /outputs/butterfly
```

The [butterfly evaluation](../../../../evaluation/butterfly/README.md) compares 100 generated images from seeds 42 through 141 with 70 Imageomics test specimens. It resizes the reference images to 512 × 512 with RGB bicubic interpolation. Both platforms run Clean-FID on the CPU with batches of 8 and KID seed 0. The archived FID was 191.1920 on C500 and 191.1347 on A100. [Imageomics dataset](https://huggingface.co/datasets/imageomics/Curated_GoldStandard_Hoyal_Cuthill/tree/1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c)

```sh
python3 -m evaluation.butterfly.evaluate_MUXIC500
```
