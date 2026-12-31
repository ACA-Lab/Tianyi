# diffusers/ddpm-cifar10-32-demo on Ascend 910B

Sample one image at a time with the [Hugging Face checkpoint](https://huggingface.co/diffusers/ddpm-cifar10-32-demo) and 1,000 DDPM steps.

```bash
bash tianyi/platforms/Ascend_910B/ddpm_cifar10_demo/run.sh --seed 42 --output-dir /outputs/ddpm_cifar10_demo
```

Evaluate seeds 42–141 against the first 100 test images per class from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). Clean-FID extracts features on the NPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ddpm_cifar10_demo
```
