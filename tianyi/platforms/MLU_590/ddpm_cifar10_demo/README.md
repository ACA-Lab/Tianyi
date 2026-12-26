# Diffusers CIFAR-10 DDPM demo on MLU590

This DDPM generates 32×32 RGB images from noise using a U-Net trained on CIFAR-10. It uses the same FP32 checkpoint and 1,000-step schedule as A100. The MLU sampler uses a CPU approximation of CUDA Philox for the initial and scheduler noise draws. [Checkpoint](https://huggingface.co/diffusers/ddpm-cifar10-32-demo/tree/e3add206d764db104c341b30a8ea37ee957faf99)

```bash
bash tianyi/platforms/MLU_590/ddpm_cifar10_demo/run.sh --seed 42 --count 1 --output-dir /outputs/ddpm_cifar10_demo
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model ddpm_cifar10_demo
```

Clean-FID and KID compare 100 images generated with seeds 42–141 against the first 100 test images per class from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). [Evaluation protocol](../../../../evaluation/clean_fid/README.md)
