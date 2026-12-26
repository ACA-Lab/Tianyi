# diffusers/ddpm-cifar10-32-demo on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/diffusers/ddpm-cifar10-32-demo) and [A100 settings](../../../models/ddpm_cifar10_demo/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ddpm_cifar10_demo/run.sh --seed 42 --output-dir /outputs/ddpm_cifar10_demo
```

Evaluate seeds 42–141 against the first 100 test images per class from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model ddpm_cifar10_demo
```
