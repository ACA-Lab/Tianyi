# DDPM EMA CIFAR-10 on MLU590

This unconditional DDPM generates 32 × 32 RGB images using the published EMA U-Net and DDPM scheduler. It uses FP32, 1,000 denoising steps and one seed per image. Inference runs on MLU590 and uses the same CPU Philox approximation for noise as the other CIFAR-10 DDPM adapters. [Checkpoint](https://huggingface.co/FrankCCCCC/ddpm_ema_cifar10/tree/6aa387f240fbb00d0e003f93a3b994f56dd98dc2)

```sh
bash tianyi/platforms/MLU_590/ddpm_ema_cifar10/run.sh --seed 42 --output-dir /outputs/ddpm_ema_cifar10
```

```sh
python3 evaluation/cifar10_kid/evaluate_MLU590.py --model ddpm_ema_cifar10
```

The evaluation generates 100 images with seeds 42–141 and computes Clean-FID KID against all 10,000 CIFAR-10 test images. [Evaluation protocol](../../../../evaluation/cifar10_kid/README.md)
