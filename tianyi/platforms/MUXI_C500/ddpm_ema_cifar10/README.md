# EMA DDPM CIFAR-10 on MetaX C500

This DDPM generates 32 × 32 RGB images without prompts or class labels. Both platforms use the author's FP32 EMA checkpoint and the published DDPM scheduler for 1,000 steps. Each call makes one image from a seeded generator on the accelerator. [Published checkpoint](https://huggingface.co/FrankCCCCC/ddpm_ema_cifar10/tree/6aa387f240fbb00d0e003f93a3b994f56dd98dc2)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/ddpm_ema_cifar10/run.sh --seed 42 --count 1 --output-dir /outputs/ema-cifar10
```

The [CIFAR-10 KID evaluation](../../../../evaluation/cifar10_kid/README.md) compares 100 generated images, from seeds 42 through 141, with the complete 10,000-image test split. Both platforms extract Inception features on the accelerator in batches of 32. The archived KID was 0.00146996 on C500 and 0.00144617 on A100. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

```sh
python3 -m evaluation.cifar10_kid.evaluate_MUXIC500
```
