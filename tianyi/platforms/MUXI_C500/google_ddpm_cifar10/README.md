# Google DDPM CIFAR-10 on MetaX C500

This unconditional DDPM generates 32 × 32 color images. C500 and A100 load the same published FP32 U-Net and run its DDPM scheduler for 1,000 steps with the seed applied on the accelerator. [Published checkpoint](https://huggingface.co/google/ddpm-cifar10-32/tree/267b167dc01f0e4e61923ea244e8b988f84deb80)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/google_ddpm_cifar10/run.sh --seed 42 --count 1 --output-dir /outputs/google-cifar10
```

The [Clean-FID evaluation](../../../../evaluation/clean_fid/README.md) compares 100 generated images, from seeds 42 through 141, with the first 100 images per class in the CIFAR-10 test split. It scores in batches of 16 on the accelerator. The archived FID was 158.1923 on C500 and 158.2039 on A100. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model google_ddpm_cifar10
```
