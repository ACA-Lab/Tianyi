# google/ddpm-cifar10-32 on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/google/ddpm-cifar10-32) and [A100 settings](../../../models/google_ddpm_cifar10/config.json).

```bash
bash tianyi/platforms/Ascend_910B/google_ddpm_cifar10/run.sh --seed 42 --output-dir /outputs/google_ddpm_cifar10
```

Evaluate seeds 42–141 against the first 100 test images per class from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model google_ddpm_cifar10
```
