# DDPM EMA CIFAR-10

Sample unconditional 32 × 32 RGB images from the EMA U-Net with its published DDPM scheduler. Inference uses FP32, 1,000 steps and a per-image CUDA generator. [Checkpoint](https://huggingface.co/FrankCCCCC/ddpm_ema_cifar10/tree/6aa387f240fbb00d0e003f93a3b994f56dd98dc2)

```sh
bash tianyi/models/ddpm_ema_cifar10/run.sh --seed 42 --output-dir /outputs/cifar10
python3 evaluation/cifar10_kid/evaluate.py --model ddpm_ema_cifar10
```

The A100 evaluation compared 100 generated images with all 10,000 test images. Its polynomial KID was **0.0014461672387941972**, with a companion FID of **143.508894**. [Evaluation](../../../evaluation/cifar10_kid/README.md)
