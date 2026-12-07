# DDPM CIFAR-10 demo on MetaX C500

This DDPM generates 32 × 32 RGB images without conditioning. Both platforms use the same published FP32 U-Net and DDPM scheduler, with 1,000 steps per image and a seeded generator on the accelerator. [Published checkpoint](https://huggingface.co/diffusers/ddpm-cifar10-32-demo/tree/e3add206d764db104c341b30a8ea37ee957faf99)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the model files and writes numbered PNGs to the mounted output directory.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_cifar10_demo/run.sh --seed 42 --count 1 --output-dir /outputs/cifar10
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 images generated with seeds 42 through 141 against the first 100 test images in each CIFAR-10 class. FID and KID run on the accelerator with batches of 16. The archived FID was 158.1892 on C500 and 158.2039 on A100. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ddpm_cifar10_demo
```
